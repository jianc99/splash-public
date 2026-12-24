"""JSON Schema validation with bounded work, and patterns as the grammar reads them."""

import copy
import json
import math
import re
import threading
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import batched

import attrs
import regex
from jsonschema import FormatChecker, ValidationError, validators
from jsonschema.exceptions import (
    SchemaError,
    UndefinedTypeCheck,
    _WrappedReferencingError,
)
from llguidance import LLMatcher, LLParserLimits, LLTokenizer
from referencing import Registry
from referencing.exceptions import Unresolvable

from .errors import APIError
from .lru import LRUCache, memoized


class SchemaEvaluationError(Exception):
    """A validator could not evaluate an already accepted schema."""


class _Validation(threading.local):
    # Whether a $ref's target accepts a value, by the ids of both and the dialect.
    verdicts = None
    # How many of the evaluations under way want only a verdict.
    verdicts_only = 0

    def __init__(self):
        # The matcher of each pattern an answer's strings were held to.
        self.matchers = {}


_validation = _Validation()

# A character class of a pattern, or a Unicode property alone.
_CLASS = regex.compile(
    r"\\[^pP](*SKIP)(*FAIL)"
    r"|(\\[pP](?:\{[^}]*\}|.)|\[\^?-*\]?(?:\\.|[^\\\[\]]|(?1))*+\])",
    regex.DOTALL,
)


def grammar_pattern(pattern):
    """`pattern` as the grammar takes it. LLGuidance 1.11.0 lets a class of every control
    character write \\" and \\\\ too, even [^"], so no class takes NUL."""
    return _CLASS.sub(r"[\1&&[^\\x00]]", pattern)


def _pattern_grammar(pattern):
    string = {"type": "string", "pattern": grammar_pattern(pattern)}
    return f"%llguidance {{}}\nstart: %json {json.dumps(string)}\n"


# Checking a pattern compiles a grammar, and a client sends the same schemas every turn.
PATTERN_CHECK_CACHE_SIZE = 1024
PATTERN_CHECK_CACHE_BYTES = 8 * 1024 * 1024
_pattern_checks_lock = threading.Lock()
_pattern_checks = LRUCache(PATTERN_CHECK_CACHE_BYTES, PATTERN_CHECK_CACHE_SIZE)


def grammar_takes_pattern(pattern):
    """Whether the grammar compiler takes a JSON Schema `pattern`: it rejects
    look-around, word boundaries and backreferences."""

    def check():
        grammar = _pattern_grammar(pattern)
        # The escapes are ASCII, so the length bounds the pattern's bytes.
        return not LLMatcher.validate_grammar(grammar), len(grammar)

    return memoized(_pattern_checks, _pattern_checks_lock, pattern, check)


# A token per byte.
_BYTES = LLTokenizer("byte", slices=[])
# The grammar that wrote a string took the same states of its pattern, within bounds.
_UNBOUNDED = LLParserLimits(initial_lexer_fuel=2**62)


def _matches(pattern, value):
    """Whether the grammar of `pattern` writes the string `value`: a second engine would
    read some patterns otherwise, and refuse what the grammar let the model write."""
    matchers = _validation.matchers
    if pattern not in matchers:
        matchers[pattern] = LLMatcher(
            _BYTES, _pattern_grammar(pattern), log_level=0, limits=_UNBOUNDED
        )
    matcher = matchers[pattern].deep_copy()
    # The grammar writes DEL as an escape alone.
    text = json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    # In parts, as a call keeps every other thread from running.
    parts = batched(text.encode(errors="surrogatepass"), 256)
    return (
        all(matcher.consume_tokens(part) for part in parts) and matcher.is_accepting()
    )


def _pattern(validator, pattern, instance, schema):
    if validator.is_type(instance, "string") and not _matches(pattern, instance):
        yield ValidationError("string does not match its pattern")


def _pattern_properties(validator, patterns, instance, schema):
    if validator.is_type(instance, "object"):
        for pattern, subschema in patterns.items():
            for key, value in instance.items():
                if _matches(pattern, key):
                    yield from validator.descend(
                        value, subschema, path=key, schema_path=pattern
                    )


def _additional_properties(validator, additional, instance, schema):
    if validator.is_type(instance, "object"):
        properties = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        for key, value in instance.items():
            if key not in properties and not any(
                _matches(pattern, key) for pattern in patterns
            ):
                if additional is False:
                    yield ValidationError(
                        "additional property is not allowed", path=[key]
                    )
                elif isinstance(additional, dict):
                    yield from validator.descend(value, additional, path=key)


# Chained $refs can evaluate one schema on one value exponentially often: keep each
# verdict, by ids that hold through the validation, and evaluate again only for errors.
def _ref(validator, ref, instance, schema):
    try:
        resolved = validator._resolver.lookup(ref)
    except Unresolvable as error:
        # As jsonschema raises it.
        raise _WrappedReferencingError(error) from error
    target = resolved.contents
    if (
        isinstance(target, dict)
        and "$dynamicAnchor" in target
        and target["$dynamicAnchor"] == ref.partition("#")[2]
    ):
        return
    errors = validator.descend(instance, target, resolver=resolved.resolver)
    if _validation.verdicts is None:
        yield from errors
        return
    verdicts = _validation.verdicts[id(target), type(validator)]
    verdict = verdicts.get(id(instance))
    if verdict:
        return
    if verdict is False and _validation.verdicts_only:
        yield ValidationError(f"{ref!r} rejects the value")
        return
    for error in errors:
        verdicts[id(instance)] = False
        yield error
    verdicts.setdefault(id(instance), True)


# Wants only verdicts, where jsonschema's anyOf keeps each failing branch's errors.
def _any_of(validator, any_of, instance, schema):
    _validation.verdicts_only += 1
    try:
        for subschema in any_of:
            if next(validator.descend(instance, subschema), None) is None:
                return
    finally:
        _validation.verdicts_only -= 1
    yield ValidationError(f"{instance!r} is not valid under any of the given schemas")


# Keywords the grammar does not enforce, some slow to check. Letting them all be, with
# oneOf read as anyOf, only accepts more: no answer jsonschema validates fails.
LET_BE = (
    "unevaluatedProperties",
    "unevaluatedItems",
    "$dynamicRef",
    "$recursiveRef",
    "uniqueItems",
    "not",
    # With its then and else.
    "if",
    # With its minContains and maxContains.
    "contains",
    "disallow",
)


def _let_be(validator, value, instance, schema):
    return ()


def _multiple_of(validator, step, instance, schema):
    if not validator.is_type(instance, "number") or abs(instance) == math.inf:
        return
    if isinstance(step, int) and isinstance(instance, int):
        failed = instance % step
    else:
        # In decimals: 19.99 / 0.01 is not whole in binary.
        exact, value = Fraction(repr(step)), Fraction(repr(instance))
        nearest = round(value / exact) * exact
        # A double is the one nearest to the multiple that the grammar took.
        failed = nearest != value and (
            isinstance(instance, int) or float(nearest) != instance
        )
    if failed:
        yield ValidationError(f"{instance!r} is not a multiple of {step}")


def json_objects(value):
    """Yield every object in a JSON document."""
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            yield value
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


# Keywords whose values are schemas. `dependencies`, and draft 3's `type` and
# `disallow` lists, may hold names beside them.
SCHEMA_MAP_KEYWORDS = {
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
}
SUBSCHEMA_KEYWORDS = {
    "items",
    "prefixItems",
    "additionalItems",
    "contains",
    "additionalProperties",
    "unevaluatedItems",
    "unevaluatedProperties",
    "propertyNames",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "contentSchema",
    "extends",
}


def _schemas_in(keyword, value):
    if keyword in SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
        return value.values()
    if keyword == "dependencies" and isinstance(value, dict):
        return [child for child in value.values() if not isinstance(child, list)]
    if keyword in SUBSCHEMA_KEYWORDS:
        return value if isinstance(value, list) else (value,)
    if keyword in ("type", "disallow") and isinstance(value, list):
        return [child for child in value if isinstance(child, dict)]
    return ()


def subschemas(schema):
    """Yield `schema` and every schema nested under it, never names or literal data."""
    yield schema
    if not isinstance(schema, dict):
        return
    for key, item in schema.items():
        for child in _schemas_in(key, item):
            yield from subschemas(child)


def _known_type(base, name):
    try:
        base.TYPE_CHECKER.is_type(None, name)
    except UndefinedTypeCheck:
        return False
    return True


@lru_cache(maxsize=8)
def _bounded_class(base):
    keywords = {
        "$ref": _ref,
        "pattern": _pattern,
        "patternProperties": _pattern_properties,
        "additionalProperties": _additional_properties,
    } | dict.fromkeys(LET_BE, _let_be)
    # Draft 3 has neither.
    if "anyOf" in base.VALIDATORS:
        keywords |= {"anyOf": _any_of, "oneOf": _any_of}
    # Draft 3 has divisibleBy instead.
    if "multipleOf" in base.VALIDATORS:
        keywords["multipleOf"] = _multiple_of
    bounded = validators.extend(base, keywords)
    validate, evolve = bounded.validate, bounded.evolve

    def bounded_validate(self, instance):
        _validation.verdicts = defaultdict(dict)
        try:
            validate(self, instance)
        finally:
            _validation.verdicts = None
            _validation.matchers = {}

    # evolve takes the unbounded class a $schema names, which a reference can reach.
    def bounded_evolve(self, **changes):
        schema = changes.get("schema")
        if isinstance(schema, dict) and "$schema" in schema:
            dialect = base
            if isinstance(schema["$schema"], str):
                dialect = validators.validator_for(schema, default=base)
            changes["schema"] = {k: v for k, v in schema.items() if k != "$schema"}
            if dialect is not base:
                for field in attrs.fields(bounded):
                    if field.init and field.alias not in changes:
                        changes[field.alias] = getattr(self, field.name)
                return _bounded_class(dialect)(**changes)
        return evolve(self, **changes)

    bounded.validate = bounded_validate
    bounded.evolve = bounded_evolve
    return bounded


_validator_cache_lock = threading.Lock()
_validator_cache = LRUCache(8 * 1024 * 1024, capacity=256)
# Empty: callers refuse remote references, so a schema refers only to itself.
_REGISTRY = Registry()
# True, or why the schema of a source is invalid.
_checked_schemas_lock = threading.Lock()
_checked_schemas = LRUCache(8 * 1024 * 1024, capacity=1024)


_FORMATS = FormatChecker(())


@_FORMATS.checks("regex", raises=re.error)
def _is_pattern(value):
    return (
        not isinstance(value, str)
        or grammar_takes_pattern(value)
        or bool(re.compile(value))
    )


def _check_schema(schema):
    base = validators.validator_for(schema)
    base.check_schema(schema, format_checker=_FORMATS)
    return base


def check_schema(schema):
    """Raise SchemaError unless `schema` is valid in the dialect it declares."""
    # json.dumps uses ASCII escapes, so character count equals source bytes.
    key = json.dumps(schema, sort_keys=True)

    def check():
        try:
            _check_schema(schema)
        except SchemaError as error:
            return error.message, len(key)
        return True, len(key)

    outcome = memoized(_checked_schemas, _checked_schemas_lock, key, check)
    if outcome is not True:
        raise SchemaError(outcome)


def build_validator(schema):
    # json.dumps uses ASCII escapes, so character count equals source bytes.
    key = json.dumps(schema, sort_keys=True)
    return memoized(
        _validator_cache,
        _validator_cache_lock,
        key,
        lambda: (_validator(schema), len(key)),
    )


def _validator(schema):
    """A validator of `schema`; SchemaError or APIError for a bad one."""
    base = _check_schema(schema)
    # Draft 3 accepts any type name, on which validation fails with another error.
    for node in subschemas(schema):
        if not isinstance(node, dict):
            continue
        for keyword in ("type", "disallow"):
            names = node.get(keyword)
            for name in names if isinstance(names, list) else (names,):
                if isinstance(name, str) and not _known_type(base, name):
                    raise APIError(400, f"unknown schema type: {name}")
    # For unevaluatedProperties, jsonschema matches patterns with the unbounded re.
    keywords = {key for node in json_objects(schema) for key in node}
    if {"patternProperties", "unevaluatedProperties"} <= keywords:
        raise APIError(
            400, "unevaluatedProperties with patternProperties is not supported"
        )
    validated = copy.deepcopy(schema)
    # Without $schema, evolve keeps the bounded class at a local reference.
    for node in subschemas(validated):
        if isinstance(node, dict) and "$schema" in node:
            if validators.validator_for(node) is not base:
                raise APIError(400, "mixed schema dialects are not supported")
            node.pop("$schema")
    return _bounded_class(base)(validated, registry=_REGISTRY)
