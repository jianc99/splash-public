"""Tool and response-format schema normalization and llguidance grammars."""

from __future__ import annotations

import copy
import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from itertools import chain
from typing import NamedTuple
from urllib.parse import unquote

from jsonschema import validators
from jsonschema.exceptions import SchemaError

from .errors import APIError
from .schema_validation import (
    LET_BE,
    SCHEMA_MAP_KEYWORDS,
    SUBSCHEMA_KEYWORDS,
    build_validator,
    check_schema,
    grammar_pattern,
    grammar_takes_pattern,
    schemas_in,
    subschemas,
)

# In characters. Reading strips NAME_SPACE around a name, so none may start or end with it.
MAX_NAME_LENGTH = 256
NAME_SPACE = " \t\n\r"
TAG_NAME_RULE = (
    f"1 to {MAX_NAME_LENGTH} characters in NFC, without <, >, line breaks, "
    "lone surrogates or surrounding whitespace"
)


def is_tag_name(name):
    """Whether `name` reads back from a call's tags as written. A tokenizer may
    normalize text to NFC, and none spells a lone surrogate."""
    return (
        isinstance(name, str)
        and 0 < len(name) <= MAX_NAME_LENGTH
        and name == name.strip(NAME_SPACE)
        and not any(character in name for character in "<>\n\r")
        and not any("\ud800" <= character <= "\udfff" for character in name)
        and unicodedata.is_normalized("NFC", name)
    )


def _letters(name):
    return "".join(filter(str.isalnum, name.casefold()))


# Levels of nested objects and arrays: reading a schema recurses several frames a level.
MAX_SCHEMA_DEPTH = 64

# Bytes of schemas that framing may produce, as pathological schemas expand
# exponentially: one budget for a request's strict tools and one for its others.
MAX_FRAMED_SCHEMA_BYTES = 16 * 1024 * 1024


class ResponsesTool(NamedTuple):
    """How a Responses request names a tool that the model sees by an alias."""

    namespace: str | None
    name: str
    # "function", "tool_search" or "custom", whose input is a function's one string.
    kind: str


@dataclass(frozen=True, kw_only=True)
class ToolPolicy:
    """How a request's tool calls are generated and read."""

    # The parameter schema of each tool a call may name; None where it cannot be read.
    schemas: dict
    required: bool
    parallel: bool
    # The tools whose arguments are generated to their schemas.
    strict: frozenset
    # Whether output needs a grammar; under tool_choice none, it lets no call start.
    constrained: bool
    # By the name the model sees; empty for other APIs.
    responses_tools: dict[str, ResponsesTool] = field(default_factory=dict)
    # Every tool the request declares, whatever a call may name; None for those of schemas.
    declared: frozenset | None = None

    @property
    def names(self):
        return frozenset(self.schemas) if self.declared is None else self.declared

    @cached_property
    def _names_by_case(self):
        names = {}
        for name in self.names:
            names.setdefault(name.casefold(), []).append(name)
        return names

    @cached_property
    def _namespaces(self):
        named = [name.partition(".")[0] for name in self.names if "." in name]
        named += [tool.namespace for tool in self.responses_tools.values()]
        return {namespace.casefold() for namespace in named if namespace}

    def _matches(self, name):
        """The declared tool `name`, or else each that matches it whatever the case."""
        if name in self.names:
            return [name]
        return self._names_by_case.get(name.casefold(), [])

    def declared_name(self, name, namespaces=False):
        """The one declared tool `name` names, or None. With `namespaces`, an unmatched
        NAMESPACE.NAME is NAME, unless another tool is in NAMESPACE, is it, or ends in both."""
        matches = self._matches(name)
        namespace, dot, function = name.partition(".")
        if (
            not matches
            and namespaces
            and dot
            and namespace.casefold() not in self._namespaces
        ):
            matches = self._matches(function)
            letters = _letters(name)
            ends = [tool for tool in self.names if _letters(tool).endswith(letters)]
            if not {*self._matches(namespace), *ends} <= set(matches):
                return None
        return matches[0] if len(matches) == 1 else None

    @cached_property
    def argument_schemas(self):
        """Each strict tool's arguments as its grammar generates them. The grammars are
        built together, so one budget bounds them."""
        budget = [MAX_FRAMED_SCHEMA_BYTES]
        return {
            name: tool_argument_schema(_strict_tool_schema(schema), budget)
            for name, schema in self.schemas.items()
            if name in self.strict
        }


def offers_calls(policy):
    return policy is not None and bool(policy.schemas)


class ParameterTypes:
    """The JSON types by which the values of a request's tool calls convert. A schema that
    cannot be read gives none: the request was accepted, so nothing can be refused here."""

    def __init__(self, policy):
        self._policy = policy
        # By tool, read as calls name them; the budget is for the tools that are not strict.
        self._types = {}
        self._budget = [MAX_FRAMED_SCHEMA_BYTES]

    def of(self, name):
        """The types of tool `name`'s declared parameters, and those of any other."""
        if name not in self._types:
            self._types[name] = self._read(name)
        return self._types[name]

    def _read(self, name):
        policy = self._policy
        try:
            if name in policy.strict:
                shape = policy.argument_schemas[name]

                def read(value):
                    # A framed value is a schema of its own.
                    return schema_types(value, value)

            else:
                schema = _json_type_names(policy.schemas.get(name))
                if schema is None:
                    return {}, None
                shape = _argument_shape(schema, self._budget)
                read = _type_reader(schema)
            return (
                {
                    parameter: read(value)
                    for parameter, value in shape["properties"].items()
                },
                read(shape["additionalProperties"]),
            )
        except (APIError, RecursionError):
            return {}, None


def _check_depth(schema, invalid):
    """Refuse a schema nested too deep. Call before anything recurses into it."""
    pending = [(schema, 1)]
    while pending:
        value, depth = pending.pop()
        if isinstance(value, (dict, list)):
            if depth > MAX_SCHEMA_DEPTH:
                raise APIError(
                    400, f"{invalid}: nested more than {MAX_SCHEMA_DEPTH} levels deep"
                )
            children = value.values() if isinstance(value, dict) else value
            pending.extend((child, depth + 1) for child in children)


def _remote_ref(schema):
    for node in subschemas(schema):
        if isinstance(node, dict):
            if "$schema" in node and not isinstance(node["$schema"], str):
                raise APIError(400, "$schema must be a string")
            for key in ("$ref", "$dynamicRef", "$recursiveRef"):
                if key not in node:
                    continue
                # Draft 4 leaves $ref unchecked, and anything but a string breaks validation.
                ref = node[key]
                if not isinstance(ref, str):
                    raise APIError(400, f"{key} must be a string")
                if not ref.startswith("#"):
                    return ref
    return None


SCHEMA_ANNOTATIONS = {
    "$comment",
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
}


# The grammar compiler expands these keywords into work proportional to their values, so
# a huge bound would exhaust memory. Larger bounds are left out of the grammar.
GRAMMAR_BOUND_KEYWORDS = ("minItems", "maxItems", "multipleOf")
MAX_GRAMMAR_BOUND = 256

# A model that prefers whitespace to every token allowed next would write it until
# max_tokens. The bound still takes deep pretty printing; strings are not bounded.
MAX_WHITESPACE = 64
WHITESPACE = rf"[ \t\n\r]{{0,{MAX_WHITESPACE}}}"
WHITESPACE_RULE = f"WS: /{WHITESPACE}/"


def _reached(root):
    """Each schema object that a value of `root` can be held to: `root`, the schemas in
    it and those its references lead to, but no definition that nothing refers to."""
    met, pending = set(), [root]
    while pending:
        node = pending.pop()
        if not isinstance(node, dict) or id(node) in met:
            continue
        met.add(id(node))
        yield node
        if "$ref" in node:
            pending.append(_referenced(node, root))
        for keyword, value in node.items():
            if keyword not in ("$defs", "definitions"):
                pending.extend(schemas_in(keyword, value))


def _check_circles(root):
    """Refuse references that only lead in a circle: no value is one of such a schema."""
    # The schemas not known to lead elsewhere, each with groups of which it needs one,
    # and those that need each.
    circling, needing = {}, defaultdict(list)
    for node in _reached(root):
        groups = [[schema] for schema in _keyword(node, "allOf", list, [])]
        groups += [_keyword(node, union, list, []) for union in ("anyOf", "oneOf")]
        if "$ref" in node:
            groups.append([_referenced(node, root)])
        circling[id(node)] = [set(map(id, group)) for group in groups if group]
        for schema in chain.from_iterable(groups):
            needing[id(schema)].append(id(node))
    pending = list(circling)
    while pending:
        key = pending.pop()
        if key in circling and not any(
            group <= circling.keys() for group in circling[key]
        ):
            del circling[key]
            pending += needing[key]
    if circling:
        raise APIError(400, "schema references only lead in a circle")


# In a row, before a required one or the object's end: the parser reads four items for
# each at every token (constraints.PARSER_LIMITS).
MAX_OPTIONAL_PROPERTIES = 500


def _check_optional_properties(node):
    """Refuse an object of more optional properties than the parser can choose from."""
    required = {
        name for name in _keyword(node, "required", list, []) if isinstance(name, str)
    }
    optional = 0
    for name in _keyword(node, "properties", dict, {}):
        optional = 0 if name in required else optional + 1
        if optional > MAX_OPTIONAL_PROPERTIES:
            raise APIError(
                400,
                "unsupported output schema: an object has more than "
                f"{MAX_OPTIONAL_PROPERTIES} optional properties in a row",
            )


def _check_constants(node):
    """Refuse a listed integer between two doubles: LLGuidance would write one of them."""
    constants = _enumeration(node)
    if constants and json.loads(json.dumps(constants), parse_int=float) != constants:
        raise APIError(
            400,
            "unsupported output schema: a listed integer is beyond the 2**53 up to "
            "which the output grammar holds each exactly",
        )


def _bound(node, keyword):
    """The number `keyword` of `node` holds, or None."""
    bound = node.get(keyword)
    return bound if type(bound) in (int, float) and abs(bound) < 1e300 else None


def _restate_bounds(node):
    """State the bounds of `node` so that LLGuidance 1.11.0 lets every number within
    them be written, and end where it may."""
    step = _bound(node, "multipleOf")
    step = Fraction(repr(step)) if isinstance(step, float) and step > 0 else None
    limits = {}
    for name, outward, tightest in (("Minimum", -1, max), ("Maximum", 1, min)):
        keyword, other = name.lower(), f"exclusive{name}"
        inclusive, exclusive = _bound(node, keyword), _bound(node, other)
        if node.get(other) is True:
            # Drafts 3 and 4 make the other keyword's bound exclusive.
            inclusive, exclusive = None, inclusive
        bounds = []
        if inclusive is not None:
            edge = Fraction(repr(inclusive))
            if step and edge % step == 0:
                # By steps of 0.25 it writes 2.5 as 2.50 alone, which a maximum of 2.5
                # refuses. Half a step further is no other multiple.
                edge += outward * step / 2
            inclusive = float(edge)
            if outward * Fraction(repr(inclusive)) > outward * edge:
                # Of the two doubles around a large integer, the one within.
                inclusive = math.nextafter(inclusive, -outward * math.inf)
            bounds.append(inclusive)
        if exclusive is not None:
            # Past an exclusive bound it lets no number end in 0: 0.250 goes on to
            # 0.2501. It can read a bound one double off, so the next is not enough.
            bounds.append(math.nextafter(exclusive, -outward * math.inf, steps=4))
        if bounds:
            node.pop(other, None)
            node[keyword] = limits[keyword] = tightest(bounds)
    least, most = limits.get("minimum", -math.inf), limits.get("maximum", math.inf)
    if 0 < least < 1e-300:
        del node["minimum"]
        sides = {"exclusiveMinimum": 0}, {"minimum": 1e-6}
    elif 0 < -most < 1e-300:
        del node["maximum"]
        sides = {"exclusiveMaximum": 0}, {"maximum": -1e-6}
    elif (
        limits
        and least < 0 <= most
        and "number" in _keyword(node, "type", (str, list), "number")
    ):
        sides = limits, {"maximum": -1e-6}
    else:
        return
    # It holds a range to zero as an exclusive bound, also from below where the range
    # goes on above: from a millionth on, a second schema lets a number end in 0.
    node["allOf"] = [*_keyword(node, "allOf", list, []), {"anyOf": list(sides)}]


def _grammar_compatible_schema(schema):
    """The constraints of `schema` the grammar compiler takes."""
    output = copy.deepcopy(schema)
    for node in list(_reached(output)):
        _check_optional_properties(node)
        _check_constants(node)
        node.pop("propertyNames", None)
        pattern = node.pop("pattern", None)
        if isinstance(pattern, str) and grammar_takes_pattern(pattern):
            node["pattern"] = grammar_pattern(pattern)
        if isinstance(patterns := node.get("patternProperties"), dict):
            node["patternProperties"] = {
                grammar_pattern(pattern): child for pattern, child in patterns.items()
            }
        for key in GRAMMAR_BOUND_KEYWORDS:
            bound = node.get(key)
            if isinstance(bound, (int, float)) and bound > MAX_GRAMMAR_BOUND:
                del node[key]
        _restate_bounds(node)
    if output is True:
        # Any value, with the whitespace between its tokens bounded.
        output = {}
    if isinstance(output, dict):
        output["x-guidance"] = {"lenient": True, "whitespace_pattern": WHITESPACE}
    return output


# Keywords that jsonschema asserts and llguidance drops or ignores, each with the values
# that ask nothing. A strict response format holding one is refused.
UNENFORCED_KEYWORDS = {
    "not": None,
    "if": None,
    "dependentSchemas": ({},),
    "dependentRequired": ({},),
    "dependencies": ({},),
    "propertyNames": (True, {}),
    "unevaluatedProperties": (True, {}),
    "unevaluatedItems": (True, {}),
    "contains": None,
    "uniqueItems": (False,),
    "$dynamicRef": None,
    "$recursiveRef": None,
    "extends": ({}, []),
    "disallow": ([],),
    "divisibleBy": None,
}


def _pointer(path):
    """The JSON pointer of `path` in a schema, as a fragment."""
    return "#" + "".join(
        "/" + str(part).replace("~", "~0").replace("/", "~1") for part in path
    )


def _pointer_path(ref):
    """The path of a reference by pointer."""
    return tuple(
        part.replace("~1", "/").replace("~0", "~")
        for part in unquote(ref).split("/")[1:]
    )


def _schema_nodes(schema, path=()):
    """Each schema that subschemas() visits, with its path."""
    yield schema, path
    if not isinstance(schema, dict):
        return
    for key, item in schema.items():
        if key in SCHEMA_MAP_KEYWORDS and isinstance(item, dict):
            children = [((key, name), child) for name, child in item.items()]
        elif key == "dependencies" and isinstance(item, dict):
            children = [
                ((key, name), child)
                for name, child in item.items()
                if not isinstance(child, list)
            ]
        elif key in SUBSCHEMA_KEYWORDS or key in ("type", "disallow"):
            if isinstance(item, list):
                children = [
                    ((key, index), child)
                    for index, child in enumerate(item)
                    if key in SUBSCHEMA_KEYWORDS or isinstance(child, dict)
                ]
            elif key in SUBSCHEMA_KEYWORDS:
                children = [((key,), item)]
            else:
                continue
        else:
            continue
        for steps, child in children:
            yield from _schema_nodes(child, path + steps)


def _nodes_everywhere(root):
    """Each schema that _schema_nodes finds in `root` and then where a pointer alone
    leads, as to OpenAPI's components, with its path and whether a pointer alone does."""
    nodes = [(node, path, False) for node, path in _schema_nodes(root)]
    met = {id(node) for node, _, _ in nodes}
    for node, _, _ in nodes:
        ref = _keyword(node, "$ref", str, "") if isinstance(node, dict) else ""
        if unquote(ref).startswith("#/"):
            target = _referenced(node, root)
            for found, path in _schema_nodes(target, _pointer_path(ref)):
                if id(found) not in met:
                    met.add(id(found))
                    nodes.append((found, path, True))
    return nodes


def unenforced_keywords(schema):
    """What the output grammar does not enforce of a valid `schema`, as (keyword, where,
    why). oneOf counts, as the grammar enforces it as anyOf. Where a pointer alone leads,
    what the check lets be does not count."""
    asserted = validators.validator_for(schema).VALIDATORS
    found = []
    for node, path, pointed in _nodes_everywhere(schema):
        if not isinstance(node, dict):
            continue
        where = _pointer(path)
        for keyword, idle in UNENFORCED_KEYWORDS.items():
            if keyword not in node or keyword not in asserted:
                continue
            if pointed and keyword in LET_BE:
                continue
            if keyword == "if" and not {"then", "else"} & node.keys():
                continue
            if idle is not None and any(
                node[keyword] == value and type(node[keyword]) is type(value)
                for value in idle
            ):
                continue
            found.append(
                (
                    keyword,
                    where,
                    f"{keyword} at {where} is not enforced by the output grammar",
                )
            )
        if (
            not pointed
            and isinstance(node.get("oneOf"), list)
            and len(node["oneOf"]) > 1
        ):
            found.append(
                (
                    "oneOf",
                    where,
                    f"oneOf at {where} is enforced only as anyOf by the output grammar",
                )
            )
        pattern = node.get("pattern")
        if isinstance(pattern, str) and not grammar_takes_pattern(pattern):
            found.append(
                (
                    "pattern",
                    where,
                    f"pattern at {where} uses look-around, a word "
                    "boundary or a backreference, which the output grammar does not "
                    "enforce",
                )
            )
        for keyword in GRAMMAR_BOUND_KEYWORDS:
            bound = node.get(keyword)
            if (
                not isinstance(bound, bool)
                and isinstance(bound, (int, float))
                and bound > MAX_GRAMMAR_BOUND
            ):
                found.append(
                    (
                        keyword,
                        where,
                        f"{keyword} {bound} at {where} is above "
                        f"{MAX_GRAMMAR_BOUND}, the largest the output grammar enforces",
                    )
                )
    return found


def _enforced_schema(schema, found):
    """What the grammar holds an answer to: `schema` without the keywords `found` names,
    and with oneOf read as anyOf."""
    output = copy.deepcopy(schema)
    places = {where for _, where, _ in found}
    keywords = {keyword for keyword, _, _ in found}
    for node, path, _ in _nodes_everywhere(output):
        if not isinstance(node, dict) or _pointer(path) not in places:
            continue
        for keyword in keywords & set(node):
            if keyword == "oneOf":
                node["anyOf"] = node.pop("oneOf")
            elif keyword == "if":
                for key in ("if", "then", "else"):
                    node.pop(key, None)
            elif keyword == "contains":
                for key in ("contains", "minContains", "maxContains"):
                    node.pop(key, None)
            elif keyword == "pattern":
                if not grammar_takes_pattern(node["pattern"]):
                    del node["pattern"]
            elif keyword in GRAMMAR_BOUND_KEYWORDS:
                bound = node[keyword]
                if isinstance(bound, (int, float)) and bound > MAX_GRAMMAR_BOUND:
                    del node[keyword]
            else:
                del node[keyword]
    return output


class BestEffortValidator:
    """Checks an answer only against what the grammar enforced. `unenforced` names the
    other keywords and where they are."""

    def __init__(self, validator, found):
        self._validator = validator
        self.unenforced = tuple((keyword, where) for keyword, where, _ in found)

    def validate(self, value):
        self._validator.validate(value)


# Keywords that apply further schemas to the instance a schema describes.
IN_PLACE_APPLICATORS = {
    "allOf",
    "not",
    "if",
    "then",
    "else",
    "dependentSchemas",
    "dependencies",
    "extends",
    "$dynamicRef",
    "$recursiveRef",
}
SCHEMA_IDENTIFIERS = {
    "$schema",
    "$id",
    "$anchor",
    "$dynamicAnchor",
    "$defs",
    "definitions",
}
# Keywords that say which properties an object takes beyond those it declares.
MORE_PROPERTIES = {"additionalProperties", "unevaluatedProperties", "patternProperties"}


def _extended(node):
    """Whether other schemas apply to the instance `node` describes, so that `node` may
    declare only some of its properties."""
    keys = set(node) - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
    if keys & IN_PLACE_APPLICATORS or ("$ref" in keys and keys != {"$ref"}):
        return True
    unions = keys & {"anyOf", "oneOf"}
    return bool(unions and keys - unions - {"type"})


def _strict_schema(schema):
    """`schema` closed to undeclared properties and items. If other schemas extend a part
    of it, only the root closes, unless it is extended too or a reference may reuse it."""
    if any(_extended(node) for node in _reached(schema)):
        if _extended(schema) or any(
            node.keys() & {"$ref", "$dynamicRef", "$recursiveRef"}
            for node in _reached(schema)
        ):
            return schema
        output = schema.copy()
        nodes = (output,)
    else:
        output = copy.deepcopy(schema)
        nodes = subschemas(output)
    for node in nodes:
        if not isinstance(node, dict):
            continue
        keys = set(node)
        # A union or a reference is closed in its alternatives or its target.
        if keys & {"anyOf", "oneOf", "$ref"}:
            continue
        kind = node.get("type")
        kinds = kind if isinstance(kind, list) else [kind]
        if "object" in kinds or (kind is None and "properties" in keys):
            if not keys & MORE_PROPERTIES:
                node["additionalProperties"] = False
        if "array" in kinds or (kind is None and "prefixItems" in keys):
            if isinstance(node.get("items"), list):
                if not keys & {"additionalItems", "unevaluatedItems"}:
                    node["additionalItems"] = False
            elif not keys & {"items", "unevaluatedItems"}:
                node["items"] = False
    return output


def _parameter_target(root):
    """Follow only pure root references: a sibling assertion can change what a target accepts."""
    node = root
    seen = set()
    while isinstance(node, dict) and (
        node.keys() - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS == {"$ref"}
    ):
        if id(node) in seen:
            return None
        seen.add(id(node))
        node = _referenced(node, root)
    return node


def _strict_tool_schema(schema):
    """A strict tool's parameters closed as an object, even if they declare no type."""
    schema = _json_type_names(schema)
    target = _parameter_target(schema)
    if target is True or (
        isinstance(target, dict)
        and not target.keys() - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
    ):
        return {"type": "object", "additionalProperties": False}
    strict = _strict_schema(schema)
    # Properties behind a pure reference describe an object too. Add its type here, as
    # the target may have other uses.
    if (
        target is not schema
        and isinstance(target, dict)
        and "properties" in target
        and "type" not in target
        and not _extended(target)
    ):
        return {**strict, "type": "object"}
    return strict


def _object_root(schema):
    """`schema` with an untyped root read as an object, as a call's arguments are one. A
    root `$ref` keeps its target's type."""
    if isinstance(schema, dict) and not schema.keys() & {"type", "$ref"}:
        return {**schema, "type": "object"}
    return schema


def _lookup_tool_reference(ref, root):
    if not isinstance(ref, str) or not ref.startswith("#"):
        raise APIError(400, "unsupported tool parameter reference")
    fragment = unquote(ref[1:])
    if not fragment:
        return root
    if fragment.startswith("/"):
        current = root
        for part in _pointer_path(ref):
            if isinstance(current, list) and re.fullmatch(r"0|[1-9][0-9]*", part):
                index = int(part)
                if index < len(current):
                    current = current[index]
                    continue
            elif isinstance(current, dict) and part in current:
                current = current[part]
                continue
            raise APIError(400, f"unresolved tool parameter reference: {ref}")
        return current
    for node in subschemas(root):
        if isinstance(node, dict) and fragment in (
            node.get("$anchor"),
            node.get("$dynamicAnchor"),
        ):
            return node
    raise APIError(400, f"unresolved tool parameter reference: {ref}")


def _referenced(node, root):
    """The schema a local reference of `node` names, or None."""
    try:
        return _lookup_tool_reference(node.get("$ref"), root)
    except APIError:
        return None


def _enumeration(node):
    """The values a schema node lists as an enum or a const, or None."""
    if "const" in node:
        return [node["const"]]
    values = node.get("enum")
    return values if isinstance(values, list) else None


# The JSON type of each kind of value json_codec reads.
JSON_TYPES = {
    type(None): "null",
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    list: "array",
    dict: "object",
}
# The JSON type each lower-case type name stands for, by its own name or an alias.
TYPE_NAMES = {name: name for name in JSON_TYPES.values()} | {
    "str": "string",
    "text": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "dict": "object",
    "list": "array",
}


def _spelled_types(kind):
    """A schema's type with aliases replaced by their JSON types, all else as written."""
    if isinstance(kind, list):
        return [
            _spelled_types(item) if isinstance(item, str) else item for item in kind
        ]
    return TYPE_NAMES.get(kind.strip().lower(), kind) if isinstance(kind, str) else kind


def _json_type_names(schema):
    """`schema` with type aliases replaced: a copy where there are any, else itself."""
    if all(
        _spelled_types(node["type"]) == node["type"]
        for node in subschemas(schema)
        if isinstance(node, dict) and "type" in node
    ):
        return schema
    output = copy.deepcopy(schema)
    for node in subschemas(output):
        if isinstance(node, dict) and "type" in node:
            node["type"] = _spelled_types(node["type"])
    return output


def _json_type(name):
    """`name` if it is a JSON type's, else None."""
    return name if name in JSON_TYPES.values() else None


def _narrowed(types, other):
    """The types of a value both `types` and `other` admit; None admits any."""
    if types is None or other is None:
        return other if types is None else types
    both = types & other
    if (
        "number" in types
        and "integer" in other
        or "integer" in types
        and "number" in other
    ):
        both |= {"integer"}
    return frozenset(both)


def schema_types(schema, root):
    """The JSON types a value of `schema` may take; None where it constrains no type."""
    return _type_reader(root)(schema)


def _type_reader(root):
    """What reads schema_types of schemas within `root`, each shared node once."""
    types = {}

    def read(node):
        if not isinstance(node, dict):
            return frozenset() if node is False else None
        if id(node) not in types:
            # A node met again inside its own reading constrains no type.
            types[id(node)] = None
            types[id(node)] = own(node)
        return types[id(node)]

    def own(node):
        kind = node.get("type")
        values = _enumeration(node)
        members = node.get("anyOf", node.get("oneOf"))
        if isinstance(kind, (str, list)):
            kinds = [kind] if isinstance(kind, str) else kind
            named = frozenset(_json_type(item) for item in kinds)
            result = None if None in named else named
        elif values is not None:
            result = frozenset(
                JSON_TYPES[type(value)] for value in values if type(value) in JSON_TYPES
            )
        elif isinstance(members, list) and members:
            union = [types for member in members if (types := read(member)) is not None]
            result = frozenset().union(*union) if union else None
        else:
            result = None
        narrowing = node.get("allOf")
        narrowing = list(narrowing) if isinstance(narrowing, list) else []
        if "$ref" in node and (target := _referenced(node, root)) is not None:
            narrowing.append(target)
        for member in narrowing:
            result = _narrowed(result, read(member))
        return result

    return read


def _literal_texts(schema, root):
    """The values of `schema` as a call's value tags write them, a string as its text
    and any other as JSON; None when the schema does not list them all."""
    texts = {}

    def read(node):
        # A node met again inside its own reading lists nothing.
        if id(node) in texts:
            return texts[id(node)]
        texts[id(node)] = None
        if not isinstance(node, dict):
            return None
        values = _enumeration(node)
        kind = node.get("type")
        kind = kind[0] if isinstance(kind, list) and len(kind) == 1 else kind
        members = node.get("anyOf", node.get("oneOf"))
        if values is not None:
            result = dict.fromkeys(
                value
                if isinstance(value, str)
                else json.dumps(value, separators=(",", ":"))
                for value in values
            )
        elif kind in ("null", "boolean"):
            result = dict.fromkeys(["null"] if kind == "null" else ["true", "false"])
        elif isinstance(members, list) and members:
            result = {}
            for member in members:
                if (member_texts := read(member)) is None:
                    result = None
                    break
                result.update(member_texts)
        elif "$ref" in node and (target := _referenced(node, root)) is not None:
            result = read(target)
        else:
            result = None
        narrowing = node.get("allOf")
        for member in narrowing if isinstance(narrowing, list) else ():
            if (member_texts := read(member)) is not None:
                result = (
                    member_texts
                    if result is None
                    else {text: None for text in result if text in member_texts}
                )
        texts[id(node)] = result
        return result

    result = read(schema)
    return None if result is None else list(result)


def _definitions(schema):
    """The $defs of `schema`; empty where it holds no object there."""
    definitions = schema.get("$defs") if isinstance(schema, dict) else None
    return definitions if isinstance(definitions, dict) else {}


def _schema_with_root(schema, root):
    def local_refs(value):
        for node in subschemas(value):
            ref = node.get("$ref") if isinstance(node, dict) else None
            if isinstance(ref, str) and ref.startswith("#"):
                yield node

    if next(local_refs(schema), None) is None:
        return schema
    root_defs, schema_defs = _definitions(root), _definitions(schema)
    name = "__splash_root"
    while name in root_defs or name in schema_defs:
        name += "_"
    prefix = f"#/$defs/{name}"

    def rebase(value):
        output = copy.deepcopy(value)
        for node in local_refs(output):
            if node["$ref"] == "#" or node["$ref"].startswith("#/"):
                node["$ref"] = prefix + node["$ref"][1:]
        return output

    output = rebase(schema)
    output["$defs"] = {**_definitions(output), name: rebase(root)}
    return output


def _schema_combination(keyword, values):
    identity = keyword == "allOf"
    # A definition reached through several references combines once.
    values = list(
        {id(value): value for value in values if value is not identity}.values()
    )
    if not values:
        return identity
    if any(value is not identity and isinstance(value, bool) for value in values):
        return not identity
    if len(values) == 1:
        return values[0]
    return {keyword: values}


def _json_size(value, limit):
    """Approximate serialized size of ``value``, counted no further than ``limit``."""
    size, pending = 0, [value]
    while pending and size <= limit:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        size += len(value) if isinstance(value, str) else 1
    return size


def _keyword(node, key, kind, default):
    """Keyword `key` of `node`, or `default` where it does not hold a `kind`."""
    value = node.get(key, default)
    return value if isinstance(value, kind) else default


def _charge(budget, size):
    """Take `size` from a framing budget, refusing what it cannot hold."""
    budget[0] -= size
    if budget[0] < 0:
        raise APIError(400, "tool parameter schemas are too complex")


def _argument_shape(root, budget):
    """A tool's properties, required names and additionalProperties, with every value a
    field may take. A keyword that holds an unexpected kind of value constrains nothing."""

    def combine(shapes, union=False):
        if union:
            shapes = [shape for shape in shapes if shape is not None]
            if not shapes:
                return None
        elif any(shape is None for shape in shapes):
            return None
        if not shapes:
            return {"properties": {}, "required": [], "additionalProperties": True}
        names = dict.fromkeys(name for shape in shapes for name in shape["properties"])
        _charge(budget, len(names) * len(shapes))
        required = set(shapes[0]["required"])
        for shape in shapes[1:]:
            if union:
                required.intersection_update(shape["required"])
            else:
                required.update(shape["required"])
        keyword = "anyOf" if union else "allOf"
        return {
            "properties": {
                name: _schema_combination(
                    keyword,
                    [
                        shape["properties"].get(name, shape["additionalProperties"])
                        for shape in shapes
                    ],
                )
                for name in names
            },
            "required": sorted(required),
            "additionalProperties": _schema_combination(
                keyword, [shape["additionalProperties"] for shape in shapes]
            ),
        }

    references = {}

    def project(node, visiting):
        if node is False:
            return None
        if not isinstance(node, dict):
            # True and a value that is not a schema constrain nothing.
            node = {}
        kind = _keyword(node, "type", (str, list), "object")
        names = [kind] if isinstance(kind, str) else kind
        # An unknown type name may stand for an object.
        if all(_json_type(name) not in (None, "object") for name in names):
            return None
        properties = dict(_keyword(node, "properties", dict, {}))
        additional = node.get("additionalProperties", True)
        patterns = list(_keyword(node, "patternProperties", dict, {}).values())
        if patterns:
            additional = _schema_combination("anyOf", [additional, *patterns])
        required = [
            name
            for name in _keyword(node, "required", list, [])
            if isinstance(name, str)
        ]
        for name in required:
            properties.setdefault(name, additional)
        shape = {
            "properties": properties,
            "required": required,
            "additionalProperties": additional,
        }
        shapes = [shape]
        ref = _keyword(node, "$ref", str, None)
        if ref is not None:
            if ref in visiting:
                raise APIError(400, "cyclic direct tool argument reference")
            if ref not in references:
                references[ref] = project(_referenced(node, root), visiting | {ref})
            shapes.append(references[ref])
        for child in _keyword(node, "allOf", list, []):
            shapes.append(project(child, visiting))
        for keyword in ("anyOf", "oneOf"):
            children = _keyword(node, keyword, list, None)
            if children is not None:
                shapes.append(
                    combine([project(child, visiting) for child in children], True)
                )
        if "if" in node:
            shapes.append(
                combine(
                    [
                        project(node.get("then", {}), visiting),
                        project(node.get("else", {}), visiting),
                    ],
                    True,
                )
            )
        for child in _keyword(node, "dependentSchemas", dict, {}).values():
            shapes.append(
                combine([project(child, visiting), project({}, visiting)], True)
            )
        choices = _enumeration(node)
        if choices is not None:
            objects = [value for value in choices if isinstance(value, dict)]
            if not objects:
                return None
            shapes.append(
                combine(
                    [
                        {
                            "properties": {
                                name: {"const": value} for name, value in obj.items()
                            },
                            "required": list(obj),
                            "additionalProperties": False,
                        }
                        for obj in objects
                    ],
                    True,
                )
            )
        return combine(shapes)

    shape = project(root, set())
    if shape is None:
        raise APIError(400, "tool parameters must allow a top-level JSON object")
    return shape


def tool_argument_schema(root, budget):
    """A strict tool's arguments as its grammar generates them: each value a schema of
    its own, with a copy of the root schema where it refers to the root."""

    def framed(value):
        # Shared definitions repeat in the serialized grammar; count them all.
        _charge(budget, _json_size(value, budget[0]))
        framed_value = _schema_with_root(value, root)
        if framed_value is not value:
            _charge(budget, _json_size(root, budget[0]))
        return framed_value

    shape = _argument_shape(root, budget)
    shape["type"] = "object"
    shape["properties"] = {
        name: framed(value) for name, value in shape["properties"].items()
    }
    shape["additionalProperties"] = framed(shape["additionalProperties"])
    return shape


def _lark_regex(pattern):
    return "/" + pattern.replace("/", r"\/") + "/"


def _text_rule(*tags):
    """The TEXT lexeme: any text that spells none of `tags`."""
    spelled = "|".join(re.escape(tag) for tag in tags)
    return "TEXT: /(?s:.*)/ & ~" + _lark_regex(f"(?s:.*)({spelled})(?s:.*)")


_RAW_VALUE = "/(?s:.*)/"


def _name(syntax):
    """The lexeme of a name the model chooses, one that reads back as written. A name in
    an attribute holds no quote: that ends the attribute, and lexing cannot back off."""
    quote = '"' if syntax.attribute_names else ""
    edge, inside = rf"[^<>{quote} \t\n\r]", rf"[^<>{quote}\n\r]"
    return _lark_regex(rf"{edge}({inside}{{0,{MAX_NAME_LENGTH - 2}}}{edge})?")


def _tags(syntax, *tags):
    """`tags` in a row: as tokens where the tokenizer has them, so that text cannot
    spell them, else as one string."""
    if syntax.tags_are_tokens:
        return " ".join(tag for tag in tags if tag)
    return json.dumps("".join(tags))


def _written(chat_format, parts):
    """`parts` of the template's text, a visible tag as its token and the rest as text."""
    return " ".join(
        part if part in chat_format.visible_tags else json.dumps(part) for part in parts
    )


def _function_opening(chat_format, name):
    """What follows the call's tag up to the arguments of a call of tool `name`."""
    syntax = chat_format.call_syntax
    if syntax.tags_are_tokens:
        return " ".join(
            part
            for part in (syntax.name_open, json.dumps(name), syntax.name_close)
            if part
        )
    return _written(chat_format, chat_format.tag_parts(syntax.function_opening(name)))


def _key_tags(syntax):
    """The tags around a parameter's name, which is a lexeme of its own: one spanning the
    tags would win over another name that starts like it, and lexing cannot back off."""
    return _tags(syntax, syntax.key_open), _tags(
        syntax, syntax.key_close, syntax.value_open
    )


def _raw_value(syntax, rule):
    """The rules of a raw value with its close: text up to the close's first spelling,
    or where tags are tokens, text that does not spell the close and then its token."""
    if syntax.tags_are_tokens:
        return [f"{rule}: RAW_VALUE {syntax.value_close}"]
    return [f"{rule}[suffix={json.dumps(syntax.value_close)}]: {_RAW_VALUE}"]


def _value_terminals(syntax):
    """The terminal that raw values read where the tags of `syntax` are tokens."""
    if not syntax.tags_are_tokens:
        return []
    spelled = _lark_regex(f"(?s:.*){re.escape(syntax.value_close)}(?s:.*)")
    return [f"RAW_VALUE: {_RAW_VALUE} & ~{spelled}"]


def _json_arguments(schema):
    """The arguments of a call whose syntax writes them as one JSON value of `schema`."""
    return (
        "%llguidance {}\nstart: %json "
        + json.dumps(_grammar_compatible_schema(schema), separators=(",", ":"))
        + "\n"
    )


def _free_arguments(syntax):
    """The arguments of a tool that is not strict: any names with raw text, or any object."""
    if syntax.arguments == "json":
        return _json_arguments({"type": "object"})
    key_open, key_close = _key_tags(syntax)
    rules = [
        "%llguidance {}",
        "start: parameter*",
        f"parameter: {key_open} NAME {key_close} value",
        *_raw_value(syntax, "value"),
        f"NAME: {_name(syntax)}",
        *_value_terminals(syntax),
    ]
    return "\n".join(rules) + "\n"


def _union_members(schema, root, met):
    """The schemas that `schema`, through references and nested unions, is only a union
    of; else `schema` itself. `met` holds the ids of those read before."""
    # A union gains nothing from a schema met again.
    if id(schema) in met:
        return
    met.add(id(schema))
    members = None
    if isinstance(schema, dict):
        keys = schema.keys() - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
        if keys == {"$ref"}:
            members = [_referenced(schema, root)]
        elif keys in ({"anyOf"}, {"oneOf"}):
            members = _keyword(schema, *keys, list, None)
        elif keys == {"allOf"} and len(_keyword(schema, "allOf", list, [])) == 1:
            members = schema["allOf"]
    if members is None:
        yield schema
    else:
        for member in members:
            yield from _union_members(member, root, met)


def _parameter_rules(rule, prefix, value_schema, syntax):
    """The rules of a strict tool's parameter, None when no value is possible. Its
    schema must be self-contained, as framing makes it: it is its own reference root."""
    closing = _tags(syntax, syntax.value_close)
    if value_schema is False:
        return None
    rules, choices, structured = [], [], []
    for member in _union_members(value_schema, value_schema, set()):
        texts = _literal_texts(member, value_schema)
        if texts is None:
            types = schema_types(member, value_schema)
            if types is None or "string" in types:
                # Any text may be the value, the listed ones among it.
                return [
                    f"{rule}: {prefix} {rule}_value",
                    *_raw_value(syntax, f"{rule}_value"),
                ]
            structured.append(member)
            continue
        for text in texts:
            if syntax.value_close in text:
                raise APIError(400, "tool parameter enum contains XML framing")
            if text:
                choices.append(json.dumps(text))
            else:
                rules.append(f"{rule}_empty_{len(rules)}:")
                choices.append(f"{rule}_empty_{len(rules) - 1}")
    if structured:
        schema = value_schema
        if choices:
            schema = {
                **{
                    key: value
                    for key, value in value_schema.items()
                    if key in SCHEMA_IDENTIFIERS
                },
                "anyOf": structured,
            }
        schema = _grammar_compatible_schema(schema)
        choices.append(f"%json {json.dumps(schema, separators=(',', ':'))}")
    if not choices:
        return None
    return [
        *rules,
        f"{rule}: {prefix} ({' | '.join(dict.fromkeys(choices))}) {closing}",
    ]


def _argument_grammar(schema, syntax):
    """The arguments of a strict tool: the declared parameters in schema order, each
    required one present, then any others the schema allows."""
    key_open, key_close = _key_tags(syntax)
    properties = schema["properties"]
    required = schema["required"]
    written = [json.dumps(syntax.escaped_name(name)) for name in properties]
    rules = []
    sequence = []
    for index, (name, value_schema) in enumerate(properties.items()):
        rule = f"parameter_{index}"
        prefix = f"{key_open} {written[index]} {key_close}"
        if value_schema is not False and not is_tag_name(name):
            raise APIError(400, "invalid tool parameter name")
        parameter_rules = _parameter_rules(rule, prefix, value_schema, syntax)
        if parameter_rules is None:
            if name in required:
                raise APIError(
                    400, f"required tool parameter cannot have a value: {name}"
                )
            continue
        rules.extend(parameter_rules)
        sequence.append(rule + ("" if name in required else "?"))
    extra_rules = _parameter_rules(
        "extra",
        f"{key_open} EXTRA_NAME {key_close}",
        schema["additionalProperties"],
        syntax,
    )
    if extra_rules is not None:
        declared = " | ".join(written)
        rules.append(
            f"EXTRA_NAME: {_name(syntax)}" + (f" & ~({declared})" if declared else "")
        )
        rules.extend(extra_rules)
        sequence.append("extra*")
    rules.extend(_value_terminals(syntax))
    return (
        "%llguidance {}\nstart:"
        + "".join(f" {item}" for item in sequence)
        + "\n"
        + "\n".join(rules)
        + "\n"
    )


def _reasoning(thinking, chat_format, reasoning=True):
    """The reasoning that may come before an answer, as the first item of the start and its
    rule. The rule takes the whitespace after it: an answer alone starts at its first token."""
    close = f"<[{chat_format.think_end_id}]>"
    if thinking:
        return "think ", f"think: TEXT {close} WS"
    if not (chat_format.think_start_ids and reasoning):
        return "", None
    opening = " ".join(f"<[{token}]>" for token in chat_format.think_start_ids)
    return "think? ", f"think: {opening} TEXT {close} WS"


def _written_tags(chat_format, text):
    """`text`, a frame or close, with its visible tags as tokens and the rest as text."""
    return _written(chat_format, chat_format.frame_tags(text))


def _json(schema):
    return "%json " + json.dumps(
        _grammar_compatible_schema(schema), separators=(",", ":")
    )


def _answer(schema, chat_format):
    """A JSON answer of `schema`, in the frame the chat format gives an answer's text."""
    answer = _json(schema)
    if chat_format.text_frames:
        opening = _written_tags(chat_format, chat_format.text_frames[0])
        close = _written_tags(chat_format, chat_format.text_close)
        answer = f"{opening} {answer} {close}"
    return answer


def _answer_text(chat_format):
    """The answer's text as a grammar item, and its rule where the format frames it."""
    if not chat_format.text_frames:
        return "TEXT", None
    opening = _written_tags(chat_format, chat_format.text_frames[0])
    close = _written_tags(chat_format, chat_format.text_close)
    return "texts", f"texts: ({opening} TEXT {close})*"


def _turn(chat_format, thinking, call, *, parallel, required, schema, reasoning=True):
    """The turn of a format whose messages close only where another follows: its messages
    with closes between them, the last with or without. `call` is None if none may start."""
    lead, lead_rule = "", None
    if thinking or not chat_format.reasoning_returns:
        # The reasoning the prompt opened, or one block before the turn.
        lead, lead_rule = _reasoning(thinking, chat_format, reasoning)
    # The rules the start names, each once, in order.
    rules = []

    def message(name, frame, text="TEXT"):
        """Adds the rule of a message in `frame`, without its close, and returns its name."""
        rule = f"{name}: {_written_tags(chat_format, frame)} {text}"
        if rule not in rules:
            rules.append(rule)
        return name

    answer_frame = chat_format.text_frames[0]
    text_close = _written_tags(chat_format, chat_format.text_close)
    call_close = chat_format.call_syntax.call_close
    closed = []
    if chat_format.reasoning_returns and reasoning:
        reason = message("reason", chat_format.think_open)
        closed.append(f"{reason} <[{chat_format.think_end_id}]>")
    if schema is None and call is not None:
        aside = (
            message("aside", chat_format.interim_frame)
            if chat_format.interim_frame
            else message("final", answer_frame)
        )
        closed.append(f"{aside} {text_close}")
    if closed:
        rules.append("pre: " + " | ".join(closed))
    before = "pre* " if closed else ""

    def last():
        """The answer, the turn's last message, with its close or without."""
        if schema is None:
            return f"{message('final', answer_frame)} ({text_close})?"
        return f"{message('answer', answer_frame, _json(schema))} ({text_close})?"

    # Past a call come more messages that each close, and a last one that need not.
    more = f"(pre | {call} {call_close})*" if closed else f"({call} {call_close})*"
    if call is None:
        body = f"({last()})?" if schema is None else last()
    elif required or schema is not None:
        # A call comes after the messages that may precede it.
        body = f"{call} ({call_close})?"
        if parallel:
            ends = f"({call})?" if schema is not None else f"({call} | {last()})?"
            body = f"{call} ({call_close} {more} {ends})?"
        if not required:
            body = f"(({body}) | ({last()}))"
    elif parallel:
        before, body = "", f"{more} ({call} | {last()})?"
    else:
        body = f"({call} ({call_close})? | {last()})?"
    if lead_rule is not None:
        rules.append(lead_rule)
    return f"{lead}{before}{body}", rules


def _turn_text_rule(chat_format):
    """Text of a message: it spells neither a tag that opens a message nor a close."""
    tags = (
        chat_format.call_syntax.call_tag,
        chat_format.think_close,
        chat_format.text_close,
    )
    return _text_rule(*dict.fromkeys(tags))


def json_grammar(schema, thinking, *, chat_format, reasoning=True):
    """The output grammar of a request with a response schema and no tools."""
    if chat_format.stop_closes:
        body, rules = _turn(
            chat_format,
            thinking,
            None,
            parallel=False,
            required=False,
            schema=schema,
            reasoning=reasoning,
        )
        grammar = ["%llguidance {}", f"start: {body}", *rules]
        grammar += [WHITESPACE_RULE, _turn_text_rule(chat_format)]
        return "\n".join(grammar) + "\n"
    think, think_rule = _reasoning(thinking, chat_format, reasoning)
    grammar = [
        "%llguidance {}",
        f"start: {think}{_answer(schema, chat_format)}",
    ]
    if think_rule is not None:
        grammar.append(think_rule)
        grammar.append(_text_rule(chat_format.think_close))
    grammar.append(WHITESPACE_RULE)
    return "\n".join(grammar) + "\n"


def normalize_response_format(value):
    """A request's response schema and its answer's validator. A strict schema is refused if
    the grammar does not enforce it all; any other is checked against what it enforces."""
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise APIError(400, "response_format must be an object")
    kind = value.get("type")
    if kind == "text":
        return None, None
    if kind == "json_object":
        schema = {"type": "object"}
    elif kind == "json_schema":
        wrapper = value.get("json_schema")
        schema = wrapper.get("schema") if isinstance(wrapper, dict) else None
        if not isinstance(schema, (dict, bool)):
            raise APIError(400, "response_format.json_schema.schema is required")
    else:
        raise APIError(400, "unsupported response_format")
    _check_depth(schema, "invalid response schema")
    if ref := _remote_ref(schema):
        raise APIError(400, f"remote schema reference is not allowed: {ref}")
    try:
        validator = build_validator(schema)
    except SchemaError as error:
        raise APIError(400, f"invalid response schema: {error.message}") from error
    _check_circles(schema)
    strict = kind == "json_schema" and value["json_schema"].get("strict")
    if strict is not None and not isinstance(strict, bool):
        raise APIError(400, "response_format.json_schema.strict must be a boolean")
    if found := unenforced_keywords(schema):
        if strict:
            raise APIError(400, f"unsupported output schema: {found[0][2]}")
        try:
            enforced = build_validator(_enforced_schema(schema, found))
        except SchemaError as error:
            raise APIError(400, f"invalid response schema: {error.message}") from error
        validator = BestEffortValidator(enforced, found)
    return schema, validator


def _check_tool_schema(name, schema):
    """Refuse a strict tool's schema that nests too deep, refers to another document or
    breaks its meta-schema. Keywords the grammar cannot enforce are left out of it."""
    _check_depth(schema, f"invalid tool schema for {name}")
    if ref := _remote_ref(schema):
        raise APIError(400, f"remote tool schema reference is not allowed: {ref}")
    try:
        check_schema(schema)
    except SchemaError as error:
        raise APIError(
            400, f"invalid tool schema for {name}: {error.message}"
        ) from error
    _check_circles(schema)


def redeclared(declarations):
    """`declarations`, mappings of names to definitions, as one: each name in the place
    of its first declaration, as its last defines it."""
    merged = {}
    for declared in declarations:
        merged |= declared
    return merged


def declared_tools(lists):
    """The tools of several normalized lists as one list, or None."""
    tools = redeclared(
        {tool["function"]["name"]: tool for tool in listed} for listed in lists
    )
    return list(tools.values()) or None


def normalize_tools(
    tools, tool_choice, parallel, responses_tools=None, declarations=()
):
    """The normalized tools of a request, its own list first and then `declarations`,
    those of its system messages, and its ToolPolicy, None where it offers no tools."""
    if parallel is None:
        parallel = True
    if not isinstance(parallel, bool):
        raise APIError(400, "parallel_tool_calls must be a boolean")
    if tools is not None and not isinstance(tools, list):
        raise APIError(400, "tools must be an array")
    if tools is None and not declarations:
        if tool_choice not in (None, "none", "auto"):
            raise APIError(400, "tool_choice requires tools")
        return [[]], None
    lists, definitions = [], []
    for listed in (tools or [], *declarations):
        normalized, defined = [], {}
        for tool in listed:
            # A tool without a type is a function, the only kind there is.
            if not isinstance(tool, dict) or tool.get("type") not in (
                None,
                "function",
            ):
                raise APIError(400, "only function tools are supported")
            if tool.get("type") is None:
                tool = {"type": "function"} | {
                    key: value for key, value in tool.items() if key != "type"
                }
            normalized.append(tool)
            function = tool.get("function")
            if not isinstance(function, dict):
                raise APIError(400, "a function tool needs a function object")
            name = function.get("name")
            if not is_tag_name(name):
                raise APIError(400, f"tool name must be {TAG_NAME_RULE}")
            if name in defined:
                raise APIError(400, f"duplicate tool name: {name}")
            schema = function.get("parameters")
            if schema is None:
                schema = {}
            if not isinstance(schema, (dict, bool)):
                raise APIError(400, f"invalid tool schema for {name}")
            strict = function.get("strict")
            if strict is not None and not isinstance(strict, bool):
                raise APIError(400, f"strict must be a boolean for tool {name}")
            if strict:
                _check_tool_schema(name, schema)
            else:
                # A schema that is not strict only gives the types its values convert
                # by, valid or not; one nested too deep to read gives none.
                try:
                    _check_depth(schema, f"invalid tool schema for {name}")
                except APIError:
                    schema = None
            defined[name] = (schema, bool(strict))
        lists.append(normalized)
        definitions.append(defined)
    latest = redeclared(definitions)
    schemas = {name: schema for name, (schema, _) in latest.items()}
    marked = {name for name, (_, strict) in latest.items() if strict}
    choice = "auto" if tool_choice is None else tool_choice
    if not schemas:
        if choice not in ("auto", "none"):
            raise APIError(400, "tool_choice requires at least one tool")
        return lists, None
    if choice == "none":
        # The prompt keeps every tool; the grammar lets no call start.
        return lists, ToolPolicy(
            schemas={},
            required=False,
            parallel=parallel,
            strict=frozenset(),
            constrained=True,
            responses_tools=responses_tools or {},
            declared=frozenset(schemas),
        )
    declared = frozenset(schemas)
    if isinstance(choice, dict):
        function = choice.get("function", {})
        name = function.get("name") if isinstance(function, dict) else None
        if (
            choice.get("type") not in (None, "function")
            or not isinstance(name, str)
            or name not in schemas
        ):
            raise APIError(400, "invalid named tool_choice")
        # The prompt keeps every tool; the grammar forces exactly one call of this one.
        schemas = {name: schemas[name]}
        parallel = False
    elif choice not in ("auto", "required"):
        raise APIError(400, "invalid tool_choice")
    strict = frozenset(marked & schemas.keys())
    # A strict tool's schema compiles into its grammar, so its references must resolve.
    for name in strict:
        for node in subschemas(schemas[name]):
            if isinstance(node, dict) and "$ref" in node:
                _lookup_tool_reference(node["$ref"], schemas[name])
    # A grammar is needed to require a call, to limit calls to one, or for strict arguments.
    policy = ToolPolicy(
        schemas=schemas,
        required=choice != "auto",
        parallel=parallel,
        strict=strict,
        constrained=choice != "auto" or not parallel or bool(strict),
        responses_tools=responses_tools or {},
        declared=declared,
    )
    return lists, policy


def tool_grammar(
    policy, thinking, response_schema=None, *, chat_format, reasoning=True
):
    """The output grammar of constrained tool calls, or of tools beside a response
    schema, whose JSON answer an auto choice admits instead of the calls."""
    syntax = chat_format.call_syntax
    if syntax.arguments == "json":
        strict_arguments = {
            name: _json_arguments(
                _object_root(_strict_tool_schema(policy.schemas[name]))
            )
            for name in policy.strict
        }
    else:
        try:
            strict_arguments = {
                name: _argument_grammar(policy.argument_schemas[name], syntax)
                for name in policy.strict
            }
        except RecursionError:
            # Chained references can recurse too deep although no schema nests that deep.
            raise APIError(
                400, "tool parameter schemas chain references too deep to read"
            ) from None
    side_grammars = []
    if len(strict_arguments) < len(policy.schemas):
        side_grammars.append(
            {"name": "free_arguments", "lark_grammar": _free_arguments(syntax)}
        )
    closing = (
        f" {_tags(syntax, syntax.arguments_close, syntax.block_close)}"
        if syntax.arguments_close
        else ""
    )
    if syntax.arguments == "json":
        closing = ' "}"'
    calls = []
    for index, name in enumerate(policy.schemas):
        arguments = "free_arguments"
        if name in strict_arguments:
            arguments = f"arguments_{index}"
            side_grammars.append(
                {"name": arguments, "lark_grammar": strict_arguments[name]}
            )
        opening = _function_opening(chat_format, name)
        if syntax.arguments == "json":
            opening += " " + json.dumps(syntax.json_prefix(name))
        rule = f"call_{index}: {syntax.call_tag} {opening} @{arguments}{closing}"
        # A turn of messages sets each call's close itself.
        calls.append(rule if chat_format.stop_closes else f"{rule} {syntax.call_close}")
    call = "(" + " | ".join(f"call_{index}" for index in range(len(calls))) + ")"
    if chat_format.stop_closes:
        body, rules = _turn(
            chat_format,
            thinking,
            call if calls else None,
            parallel=policy.parallel,
            required=policy.required,
            schema=response_schema,
            reasoning=reasoning,
        )
        main = ["%llguidance {}", f"start: {body}", *rules, *calls]
        main += [WHITESPACE_RULE, _turn_text_rule(chat_format)]
        side_grammars.insert(
            0, {"name": "tool_output", "lark_grammar": "\n".join(main) + "\n"}
        )
        return json.dumps({"grammars": side_grammars}, separators=(",", ":"))
    text, text_rule = _answer_text(chat_format)
    if not calls:
        # tool_choice "none": neither the text nor a JSON answer starts a call.
        body = text if response_schema is None else "answer"
    elif policy.required or response_schema is not None:
        body = f"{call} " + (f"({text} {call})* {text}" if policy.parallel else "WS")
        if not policy.required:
            body = f"(({body}) | answer)"
    else:
        body = f"({text} {call})* {text}" if policy.parallel else f"{text} ({call} WS)?"
    think, think_rule = _reasoning(thinking, chat_format, reasoning)
    main = ["%llguidance {}", f"start: {think}{body}"]
    if response_schema is not None and not policy.required:
        main.append(f"answer: {_answer(response_schema, chat_format)} WS")
    if think_rule is not None:
        main.append(think_rule)
    if text_rule is not None:
        main.append(text_rule)
    main.extend(
        [
            *calls,
            WHITESPACE_RULE,
            _text_rule(syntax.call_tag, chat_format.think_close),
        ]
    )
    side_grammars.insert(
        0, {"name": "tool_output", "lark_grammar": "\n".join(main) + "\n"}
    )
    return json.dumps({"grammars": side_grammars}, separators=(",", ":"))
