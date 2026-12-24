"""Incremental model-output parsing, output blocks and final answer validation."""

import bisect
import functools
import re
import threading
from dataclasses import dataclass

from jsonschema.exceptions import ValidationError
from referencing.exceptions import Unresolvable

from . import json_codec
from .chat_format import THINK_END, THINK_START
from .errors import APIError
from .schema_validation import SchemaEvaluationError
from .tool_schema import (
    JSON_TYPES,
    MAX_NAME_LENGTH,
    NAME_SPACE,
    ParameterTypes,
    ToolPolicy,
    is_tag_name,
)

TOOL_ARGUMENT_DELTA_CHARS = 16 * 1024
# A tool_use input in a Messages history is the deepest place: five levels into a request.
MAX_ARGUMENTS_DEPTH = json_codec.MAX_DEPTH - 5
_SURROGATE = re.compile("[\ud800-\udfff]")
# StopSearch holds state for every character of every stop, which this bounds.
MAX_STOP_CHARACTERS = 16 * 1024


@functools.cache
def _marker_prefixes(markers):
    # Longest first, so that hold_partial holds the longest one.
    prefixes = {m[:n] for m in markers for n in range(1, len(m))}
    return tuple(sorted(prefixes, key=len, reverse=True))


def hold_partial(text, *markers):
    """`text` split before its longest end that begins one of `markers`."""
    prefixes = _marker_prefixes(markers)
    if text.endswith(prefixes):
        for prefix in prefixes:
            if text.endswith(prefix):
                return text[: -len(prefix)], prefix
    return text, ""


# Set after the first character of a tag spelled without the tag's own token, so that
# readers take it as text. A noncharacter, which no text sent to a client holds.
SPELLED_TAG_MARK = "﷐"


@functools.cache
def _spelling(tags):
    return re.compile("|".join(map(re.escape, sorted(tags, key=len, reverse=True))))


def _with_marks(text, marks):
    """`text` with a mark before each offset of `marks`, which must be in order."""
    pieces, at = [], 0
    for mark in marks:
        pieces += [text[at:mark], SPELLED_TAG_MARK]
        at = mark
    return "".join([*pieces, text[at:]])


class TagMarker:
    """Marks each tag that the model spelled with other tokens than the tag's own, as text
    arrives in pieces. An end that may begin a tag is held until more text decides it."""

    def __init__(self, tags):
        self.tags = tuple(tags)
        self.held = ""
        # The length of the text let out, unmarked, and the offset of each mark, in order.
        self.length = 0
        self.marks = []

    def put(self, text, tag=False):
        """What the next piece lets out, marked. `tag`: `text` is that of a tag's own token."""
        held, self.held = self.held, ""
        text = held + text
        if tag or not self.tags:
            marks = [1] if held else []
        else:
            marks = [match.start() + 1 for match in _spelling(self.tags).finditer(text)]
            text, self.held = hold_partial(text, *self.tags)
        return self._let_out(text, marks)

    def flush(self):
        """The end held at the output's end, as it is."""
        text, self.held = self.held, ""
        return self._let_out(text, [])

    def _let_out(self, text, marks):
        start = self.length
        self.length += len(text)
        if not marks:
            return text
        self.marks += [start + mark for mark in marks]
        return _with_marks(text, marks)

    def marked(self, text, start, stop):
        """The span [start, stop) of `text`, the unmarked text let out, with its marks."""
        first = bisect.bisect_right(self.marks, start)
        last = bisect.bisect_right(self.marks, stop)
        return _with_marks(
            text[start:stop], [mark - start for mark in self.marks[first:last]]
        )


def unmark(value):
    """`value`, a text, a tool call or one of its deltas, without the marks TagMarker sets."""
    if isinstance(value, str):
        return value.replace(SPELLED_TAG_MARK, "")
    if isinstance(value, dict):
        return {key: unmark(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unmark(item) for item in value]
    return value


class StopSearch:
    """Finds the first stop sequence in output that arrives in pieces. A Knuth-Morris-Pratt
    state for each stop makes a character's cost independent of the stop's length."""

    def __init__(self, stops):
        self.stops = tuple(stops)
        self._fallbacks = [_prefix_function(stop) for stop in self.stops]
        self._states = [0] * len(self.stops)

    def search(self, text):
        """The stop the output contains first and how many characters before the end of
        `text` it begins, which may be more than `text` holds; None without one."""
        first = None
        for index, (stop, fallback) in enumerate(zip(self.stops, self._fallbacks)):
            state = self._states[index]
            for position, character in enumerate(text):
                while state and stop[state] != character:
                    state = fallback[state - 1]
                if stop[state] == character:
                    state += 1
                if state == len(stop):
                    back = len(text) - position - 1 + len(stop)
                    if first is None or back > first[1]:
                        first = (stop, back)
                    break
            self._states[index] = state
        return first

    @property
    def held(self):
        """The length of the output's longest end that begins a stop."""
        return max(self._states)

    def reset(self):
        """Forget the stops the output's end began, as the text that follows is not searched."""
        self._states = [0] * len(self.stops)


def _prefix_function(text):
    """For each prefix of `text`, the length of its longest proper end that also begins `text`."""
    lengths = [0] * len(text)
    length = 0
    for index in range(1, len(text)):
        while length and text[index] != text[length]:
            length = lengths[length - 1]
        if text[index] == text[length]:
            length += 1
        lengths[index] = length
    return lengths


class ReasoningSplitter:
    """Splits output that arrives in pieces into its reasoning and its answer and drops the tags
    that frame them. A call stays in the answer as it is written, for the projector to read."""

    def __init__(self, thinking, tool_calls=False, chat_format=None, answering=False):
        self.reasoning = thinking
        self.think_open = THINK_START if chat_format is None else chat_format.think_open
        self.think_close = THINK_END if chat_format is None else chat_format.think_close
        # Whether the output may yet start with think_open, which opens its reasoning.
        self.opening = (
            not thinking
            and chat_format is not None
            and bool(chat_format.think_start_ids)
            and not chat_format.reasoning_returns
        )
        self.pending = ""
        # Whether the newlines after the reasoning's close are still to be dropped.
        self.separator = False
        self.ends = (
            (self.think_close, chat_format.call_syntax.call_open)
            if tool_calls and chat_format.calls_in_reasoning
            else (self.think_close,)
        )
        # Whether the content of the last put() begins with a call opened in the reasoning.
        self.interrupted = False
        # The tags in the answer that are not its text. A call stays whole through its
        # call_close, which may be a frame's close too.
        self.content_tags = ()
        # text_break sets two messages' texts apart: owed once a frame opens after text was sent.
        self.text_frames, self.text_break = (), ""
        self.texted = self.owes_break = False
        self.call_tag = self.call_close = None
        # What a call's opening holds between its call_tag and its name.
        self.name_open = ""
        self.in_call = False
        # What follows the call_tag in the tags it begins; the model may write a name in between.
        self.kinds = ()
        if chat_format is not None:
            self.content_tags = (
                chat_format.text_frames
                + tuple(tag for tag in (chat_format.text_close,) if tag)
                + ((self.think_open,) if chat_format.reasoning_returns else ())
            )
            self.text_frames = chat_format.text_frames
            self.text_break = chat_format.text_break
            if chat_format.text_frames:
                syntax = chat_format.call_syntax
                self.call_tag, self.call_close = syntax.call_tag, syntax.call_close
                self.name_open = syntax.name_open
                self.kinds = tuple(
                    tag[len(self.call_tag) :]
                    for tag in self.content_tags
                    if tag.startswith(self.call_tag)
                )
                self.content_tags += (self.call_tag,)
            if not thinking:
                # The start of the first message, which the prompt wrote.
                self.pending = (
                    chat_format.text_frames[0]
                    if answering
                    else chat_format.prompt_opens
                )

    def put(self, text):
        self.interrupted = False
        if self.opening:
            self.pending += text
            if len(self.pending) < len(self.think_open) and self.think_open.startswith(
                self.pending
            ):
                return []
            self.opening = False
            text, self.pending = self.pending, ""
            if text.startswith(self.think_open):
                self.reasoning = True
                text = text[len(self.think_open) :]
        if not self.reasoning:
            return self._content(text)
        return self._reasoning(text)

    def _reasoning(self, text):
        self.pending += text
        ends = [
            (index, marker)
            for marker in self.ends
            if (index := self.pending.find(marker)) >= 0
        ]
        if ends:
            end, marker = min(ends)
            reasoning = self.pending[:end]
            content = self.pending[end:]
            if marker == self.think_close:
                content = content[len(self.think_close) :]
            self.pending = ""
            self.reasoning = False
            self.separator = marker == self.think_close
            self.interrupted = not self.separator
            output = [("reasoning_content", reasoning)] if reasoning else []
            return output + self._content(content)
        ready, self.pending = hold_partial(self.pending, *self.ends)
        return [("reasoning_content", ready)] if ready else []

    def _content(self, text):
        if self.separator:
            text = text.lstrip("\n")
            if not text:
                return []
            self.separator = False
        if not self.content_tags:
            return [("content", text)]
        # Take the longest whole tag at each position, and hold an end that may begin one.
        self.pending += text
        output = []
        while True:
            if self.in_call:
                end = self.pending.find(self.call_close)
                if end < 0:
                    ready, self.pending = hold_partial(self.pending, self.call_close)
                    return output + ([("content", ready)] if ready else [])
                end += len(self.call_close)
                output.append(("content", self.pending[:end]))
                self.pending = self.pending[end:]
                self.in_call = False
                continue
            found = [
                (index, -len(tag), tag)
                for tag in self.content_tags
                if (index := self.pending.find(tag)) >= 0
            ]
            if not found:
                ready, self.pending = hold_partial(self.pending, *self.content_tags)
                return output + ([self._said(ready)] if ready else [])
            index, _, tag = min(found)
            if index:
                output.append(self._said(self.pending[:index]))
            self.pending = self.pending[index:]
            if tag == self.call_tag:
                # A name before a frame's or think_open's kind is dropped, once it is whole.
                end = self.pending.find("<", len(tag), len(tag) + MAX_NAME_LENGTH + 1)
                if end < 0:
                    if len(self.pending) <= len(tag) + MAX_NAME_LENGTH:
                        return output
                else:
                    rest = self.pending[end:]
                    if any(
                        len(rest) < len(kind) and kind.startswith(rest)
                        for kind in self.kinds
                    ):
                        return output
                    if any(rest.startswith(kind) for kind in self.kinds):
                        self.pending = tag + rest
                        continue
            # A tag that begins a longer one waits for the text that tells them apart.
            if any(
                len(longer) > len(tag) and longer.startswith(self.pending)
                for longer in self.content_tags
            ):
                return output
            self.pending = self.pending[len(tag) :]
            if tag == self.think_open:
                self.reasoning = True
                text, self.pending = self.pending, ""
                return output + self._reasoning(text)
            if tag == self.call_tag:
                output.append(("content", tag))
                self.in_call = True
            elif tag in self.text_frames:
                self.owes_break = self.texted and bool(self.text_break)

    def _said(self, text):
        """Answer text, after the break where one is owed."""
        if self.owes_break:
            text, self.owes_break = self.text_break + text, False
        self.texted = True
        return ("content", text)

    def finish(self):
        if not self.pending:
            return []
        kind = "reasoning_content" if self.reasoning else "content"
        text, self.pending = self.pending, ""
        # Output that ends in a message's header: one that names nothing is dropped, and
        # one that names something goes to the projector as a call's opening.
        if self.call_tag and text.startswith(self.call_tag):
            header = text[len(self.call_tag) :]
            name = header.removeprefix(self.name_open).split("<", 1)[0]
            openings = (*self.content_tags, self.call_tag + self.name_open)
            if not name.strip(NAME_SPACE) or any(
                opening.startswith(text) for opening in openings
            ):
                return []
        elif kind == "content" and not self.in_call:
            # Text held for the tag it might have begun.
            return [self._said(text)]
        return [(kind, text)]


_NOT_JSON = object()
# Templates that write values through Jinja's string filter spell these as Python does.
_PYTHON_LITERALS = {"True": True, "False": False, "None": None}


def _json_value(text, depth=2):
    """The JSON value `text` spells, or _NOT_JSON if it is not finite, not Unicode or
    nested too deep to send back. `depth` is its level, 1 for the arguments object."""
    try:
        value = json_codec.loads(text)
    except ValueError:
        return _NOT_JSON
    pending = [(value, depth)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, str):
            if _SURROGATE.search(item):
                return _NOT_JSON
        elif isinstance(item, (dict, list)):
            if depth > MAX_ARGUMENTS_DEPTH:
                return _NOT_JSON
            children = [*item, *item.values()] if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)
    return value


def _arguments_object(text):
    return isinstance(_json_value(text, depth=1), dict)


def convert_value(text, types):
    """A parameter's text as the JSON it spells, if that is of a declared type or no
    declared type is a string; otherwise the text. `types` must hold at least one."""
    value = _json_value(text)
    if value is _NOT_JSON:
        value = _PYTHON_LITERALS.get(text.strip(), _NOT_JSON)
        declared = (
            value is not _NOT_JSON
            and "string" not in types
            and JSON_TYPES[type(value)] in types
        )
        return value if declared else text
    if "string" in types:
        kind = JSON_TYPES[type(value)]
        declared = kind in types or (kind == "integer" and "number" in types)
        return value if declared and kind != "string" else text
    return value


def _call_name(value):
    """The function name in a call's `value`, without the space around it; None where no
    tool could be declared under it."""
    name = value.strip(NAME_SPACE) if isinstance(value, str) else None
    return name if is_tag_name(name) else None


class StreamingToolCallProjector:
    """Parses the tool calls in output that arrives in pieces, written in the layout of
    `syntax`, into OpenAI argument deltas. Without a tool policy, a call's opening is text."""

    def __init__(
        self,
        policy,
        request_id,
        structured=False,
        syntax=None,
        think_close=THINK_END,
        streaming=False,
    ):
        self.tool_types = ParameterTypes(policy) if policy is not None else None
        self.policy = policy
        # The output from the open call on, and where in it the call begins: a call that
        # is not returned is text as written.
        self.text = ""
        self.call_start = None
        # Where a closed call to return as text begins, until its end shows; all reasons so far.
        self.rejected_call = None
        self.rejections = []
        # A call streams once its arguments begin as an object, or else is held until it
        # closes. cut_call is the id of a streamed call that the output cut.
        self.streaming = streaming
        self.call_streams = False
        self.arguments_read = False
        self.cut_call = None
        self.request_id = request_id
        self.syntax = syntax
        self.think_close = think_close
        # Whether text outside calls is reasoning. A call that is not returned and an
        # opening that names no function end it, so that no answer hides in the reasoning.
        self.reasoning = False
        # Its last whitespace, sent with more of its text and dropped before its close.
        self.reasoning_space = []
        # Whether the newlines after its close are still to be dropped.
        self.separator = False
        self.text_tags = (
            (syntax.call_open, think_close) if policy is not None else (think_close,)
        )
        self.pending = ""
        self.state = "output" if structured else "content"
        self.call_index = 0
        # The open call: function_name is the declared tool it names, else its name as written.
        self.call_id = None
        self.function_name = None
        self.written_name = None
        # The types of its declared parameters, and those of any other.
        self.parameter_types = {}
        self.other_types = None
        self.parameter_names = set()
        self.argument_fragments = []
        self.parameter_count = 0
        # The open parameter, None while its value is dropped.
        self.parameter_name = None
        self.value_types = None
        self.value_streams = False
        self.value_started = False
        self.value_parts = []
        self.content_fragments = []
        # How many content fragments the stream has published, and whether the text
        # since the start or the last call has shown a visible character.
        self.streamed_count = 0
        self.text_visible = policy is None
        self.closed_calls = []

    def _emit_text(self, value, events):
        """Text outside calls, as the reasoning's or the answer's."""
        if self.reasoning:
            text = value.rstrip()
            if text:
                said = "".join([*self.reasoning_space, text])
                events.append(("reasoning_content", said))
                self.reasoning_space = []
            if len(text) < len(value):
                self.reasoning_space.append(value[len(text) :])
            return
        if self.separator:
            value = value.lstrip("\n")
            self.separator = not value
        self._emit_content(value, events)

    def _emit_content(self, value, events):
        if not value:
            return
        self.content_fragments.append(value)
        # Whitespace that starts the output or follows a call waits for visible text: between two
        # texts it goes out with the later one, elsewhere it only frames calls and is dropped.
        if not self.text_visible:
            if not value.strip():
                return
            self.text_visible = True
        unsent = self.content_fragments[self.streamed_count :]
        self.streamed_count = len(self.content_fragments)
        events.append(("content", "".join(unsent)))

    def _streamed_content(self):
        return "".join(self.content_fragments[: self.streamed_count])

    def _emit_argument(self, fragment, events):
        # A held call sends nothing until it has closed and been read as one.
        self.argument_fragments.append(fragment)
        if self.call_streams:
            events.extend(
                ("tool", {"index": self.call_index, "function": {"arguments": chunk}})
                for chunk in argument_deltas(fragment)
            )

    def _start_call(self, events):
        """Stream the open call from here on, starting with the arguments read so far."""
        if not self.streamed_count:
            # Whitespace before the first text only framed the calls.
            self.content_fragments.clear()
        events.append(self._header())
        events.extend(
            ("tool", {"index": self.call_index, "function": {"arguments": chunk}})
            for chunk in argument_deltas("".join(self.argument_fragments))
            if chunk
        )
        self.call_streams = True

    def _header(self):
        return (
            "tool",
            {
                "index": self.call_index,
                "id": self.call_id,
                "type": "function",
                "function": {"name": self.function_name},
            },
        )

    def _consumed(self):
        """Where in the output the text put() has read ends."""
        return len(self.text) - len(self.pending)

    def _not_a_call(self, name, events):
        """Read an opening that names no function as content. The call may not have streamed."""
        self.state = "content"
        self.reasoning = False
        self.call_start = None
        self.call_id = self.function_name = self.written_name = None
        self._emit_content(self.syntax.call_open + name, events)

    def _function(self, name):
        """The declared tool that `name` names, else the name as written."""
        return self.policy.declared_name(name, self.syntax.namespaces) or name

    def _begin_call(self, name, events):
        # An opening without a usable name is text, except a blank header that a call's
        # JSON object may name once it closes.
        written = _call_name(name)
        if written is None and (
            name.strip(NAME_SPACE) or self.syntax.arguments != "json"
        ):
            self._not_a_call(name, events)
            return
        self.state = "arguments"
        self.argument_fragments = []
        self.parameter_count = 0
        self.parameter_names = set()
        self.written_name = written or ""
        self._name_call(self.written_name)
        self.call_id = f"call_{self.request_id}_{self.call_index}"
        self.arguments_read = False
        if self.syntax.arguments == "json":
            self.state = "body_open"
        elif self.syntax.header_close and self.written_name not in self.policy.names:
            # A message to a declared tool's own name is a call; one to any other name
            # only if its block opens after the name.
            self.state = "header"
        else:
            self._open_arguments(events)

    def _name_call(self, name):
        self.function_name = self._function(name)
        self.parameter_types, self.other_types = self.tool_types.of(self.function_name)

    def _invoked_name(self):
        """The name in the block's invoke tag: "" if none is whole, None while it may yet be."""
        tag, close = self.syntax.invoke_open, self.syntax.invoke_close.rstrip()
        text = self.pending.lstrip(NAME_SPACE)
        if tag.startswith(text):
            return None
        name, closed, _ = text.removeprefix(tag).partition(close)
        if "<" in name or len(name) >= MAX_NAME_LENGTH + len(close):
            return ""
        return self.syntax.read_name(name.strip(NAME_SPACE)) if closed else None

    def _open_arguments(self, events):
        self.state = "arguments"
        if self.streaming:
            # Arguments the projector writes are an object from their start.
            self._start_call(events)
        self._emit_argument("{", events)

    def _key(self, name):
        separator = "," if self.parameter_count else ""
        self.parameter_count += 1
        return f"{separator}{json_codec.dumps(name)}:"

    def _begin_parameter(self, name, events):
        name = self.syntax.read_name(name.strip(NAME_SPACE))
        # A repeated parameter keeps its first value; one without a name keeps none.
        kept = name and name not in self.parameter_names
        self.parameter_names.add(name)
        self.parameter_name = name if kept else None
        self.value_types = self.parameter_types.get(name, self.other_types)
        # An untyped value or a string streams as its text; any other converts at its end.
        self.value_streams = not self.value_types or self.value_types == {"string"}
        self.value_started = False
        self.value_parts = []
        if self.value_streams and self.parameter_name is not None:
            self._emit_argument(self._key(name) + '"', events)
        self.state = "value"

    def _put_value(self, text, events):
        if self.parameter_name is None:
            return
        if not self.value_started:
            if not text:
                return
            self.value_started = True
            text = text.removeprefix(self.syntax.value_open)
        if not text:
            return
        if self.value_streams:
            self._emit_argument(json_codec.dumps(text)[1:-1], events)
        else:
            self.value_parts.append(text)

    def _end_parameter(self, text, events):
        if self.parameter_name is not None:
            if not self.value_started:
                self.value_started = True
                text = text.removeprefix(self.syntax.value_open)
            self._put_value(text, events)
            if self.value_streams:
                self._emit_argument('"', events)
            else:
                value = convert_value("".join(self.value_parts), self.value_types)
                self._emit_argument(
                    self._key(self.parameter_name) + json_codec.dumps(value), events
                )
        self.parameter_name = None
        self.value_parts = []
        self.state = "arguments"

    def _end_body(self, text, events):
        """End a call of the "json" kind, `text` the rest of its object. An object laid out
        unlike the template's is read whole, and kept as written where it holds no arguments."""
        if self.state == "body_arguments":
            text = text.rstrip()
            self._emit_argument(text.removesuffix("}"), events)
        else:
            try:
                value = json_codec.loads(text)
            except ValueError:
                value = None
            key = self.syntax.json_arguments_key
            arguments = value.get(key) if isinstance(value, dict) else None
            if isinstance(arguments, dict):
                text = json_codec.dumps(arguments)
            # A call whose header names no function is named by its object.
            named = (
                _call_name(value.get(self.syntax.json_name_key))
                if isinstance(value, dict)
                else None
            )
            if not self.written_name and named is not None:
                self.function_name = self._function(named)
            self._emit_argument(text.strip() or "{}", events)
        self._finish_call(events)

    def _finish_call(self, events):
        """Close the open call. One that was held is returned if it names a function and
        its arguments are a JSON object; otherwise it is text."""
        if self.syntax.arguments != "json":
            self._emit_argument("}", events)
        arguments = "".join(self.argument_fragments)
        readable = _arguments_object(arguments)
        if not readable:
            self.rejections.append("invalid_arguments")
        returned = self.call_streams or (readable and bool(self.function_name))
        if returned and not self.call_streams:
            if not self.streamed_count:
                # Whitespace before the first text only framed the calls.
                self.content_fragments.clear()
            events.append(self._header())
            events.extend(
                ("tool", {"index": self.call_index, "function": {"arguments": chunk}})
                for chunk in argument_deltas(arguments)
            )
        if returned:
            self.closed_calls.append(
                {
                    "id": self.call_id,
                    "type": "function",
                    "function": {"name": self.function_name, "arguments": arguments},
                }
            )
            self.call_index += 1
            self.text_visible = False
            self.call_start = None
        else:
            self.rejected_call = self.call_start
            self.reasoning = False
        self.call_id = None
        self.function_name = None
        self.written_name = None
        self.call_streams = False
        self.argument_fragments = []
        # A call of the "json" kind ended at its call_close.
        self.state = "content" if self.syntax.arguments == "json" else "closing"

    def _settle_rejected(self, events):
        """Return the rejected call to the content, once put() has read past its close."""
        start, self.rejected_call, self.call_start = self.rejected_call, None, None
        self._emit_content(self.text[start : self._consumed()], events)

    def _next_tag(self, *tags):
        """The tag of `tags` that the pending text spells first, and where."""
        found = [(index, tag) for tag in tags if (index := self.pending.find(tag)) >= 0]
        return min(found) if found else (-1, None)

    def _name(self, end):
        """The call's name, taken off the pending text up to the character `end`; "" for
        one too long, None while it may yet end."""
        index = self.pending.find(end, 0, MAX_NAME_LENGTH + 1)
        if index < 0:
            return None if len(self.pending) <= MAX_NAME_LENGTH else ""
        name, self.pending = self.pending[:index], self.pending[index:]
        return name

    def put(self, text, interrupted=False):
        """The events of `text`. `interrupted`: it begins with a call opened in the reasoning."""
        self.reasoning = self.reasoning or interrupted
        if self.call_start is None and self.rejected_call is None:
            # Outside a call only the text not yet read is kept.
            self.text = self.pending
        self.pending += text
        self.text += text
        events = []
        syntax = self.syntax
        while self.pending:
            if self.rejected_call is not None and self.state == "content":
                self._settle_rejected(events)
            if self.state == "output":
                first = self.pending.lstrip()
                if not first:
                    break
                # A structured answer is one JSON value or tool calls: a tag in a string is data.
                self.state = "content" if first.startswith("<") else "json"
            if self.state == "json":
                self._emit_content(self.pending, events)
                self.pending = ""
                break
            if self.state == "content":
                start, tag = self._next_tag(*self.text_tags)
                if tag is None:
                    ready, self.pending = hold_partial(self.pending, *self.text_tags)
                    self._emit_text(ready, events)
                    break
                self._emit_text(self.pending[:start], events)
                if tag != self.think_close:
                    self.call_start = self._consumed() + start
                    self.state = "name"
                    self.separator = False
                elif self.reasoning:
                    self.reasoning, self.separator = False, True
                self.pending = self.pending[start + len(tag) :]
                continue
            if self.state == "name":
                # The character that ends the name stays, as it may begin a tag.
                if (name := self._name(syntax.name_end)) is None:
                    break
                self._begin_call(name, events)
                continue
            if self.state == "header":
                # The name's close and the block's opening make the message a call.
                # Otherwise it is text, header included, and nothing of a call has streamed.
                close = syntax.header_close
                if self.pending.startswith(close):
                    self.pending = self.pending[len(close) :]
                    if syntax.invoke_open:
                        self.state = "invoke"
                    else:
                        self._open_arguments(events)
                elif close.startswith(self.pending):
                    break
                else:
                    self._not_a_call(self.written_name, events)
                continue
            if self.state == "invoke":
                if (name := self._invoked_name()) is None:
                    break
                if self.policy.declared_name(name, syntax.namespaces) is not None:
                    self._name_call(name)
                self._open_arguments(events)
                continue
            if self.state == "body_open":
                # A header that names no function must close; the call's object then names it.
                close = syntax.name_close
                if len(self.pending) < len(close) and close.startswith(self.pending):
                    break
                if not self.written_name and not self.pending.startswith(close):
                    self._not_a_call("", events)
                    continue
                self.pending = self.pending.removeprefix(close)
                self.state = "body_prefix"
                continue
            if self.state == "body_prefix":
                # Arguments stream if the object is laid out as the template writes it;
                # any other is read whole at the call's close.
                prefix = syntax.json_prefix(self.written_name)
                if self.pending.startswith(prefix):
                    self.pending = self.pending[len(prefix) :]
                    self.state = "body_arguments"
                elif prefix.startswith(self.pending):
                    break
                else:
                    self.state = "body"
                continue
            if (
                self.state == "body_arguments"
                and self.streaming
                and not self.arguments_read
                and self.function_name
            ):
                # A streaming call starts once its arguments begin as an object, else it is held.
                first = self.pending.lstrip()
                if not first:
                    break
                self.arguments_read = True
                if first.startswith("{"):
                    self._start_call(events)
            if self.state in ("body_arguments", "body"):
                end = self.pending.find(syntax.call_close)
                if end >= 0:
                    self._end_body(self.pending[:end], events)
                    self.pending = self.pending[end + len(syntax.call_close) :]
                    continue
                if self.state == "body_arguments":
                    # A last "}" may be the object's own close, so it waits for the text after it.
                    ready, held = hold_partial(self.pending, syntax.call_close)
                    close = len(ready.rstrip()) - 1
                    if close >= 0 and ready[close] == "}":
                        ready, held = ready[:close], ready[close:] + held
                    if ready:
                        self._emit_argument(ready, events)
                    self.pending = held
                break
            if self.state == "arguments":
                # Text between parameters is dropped, but for a tag it may begin.
                tags = syntax.argument_tags
                start, tag = self._next_tag(*tags)
                if tag is None:
                    self.pending = hold_partial(self.pending, *tags)[1]
                    break
                self.pending = self.pending[start + len(tag) :]
                if tag == syntax.key_open:
                    self.state = "parameter"
                else:
                    self._finish_call(events)
                    if tag == syntax.call_close:
                        self.state = "content"
                continue
            if self.state == "parameter":
                # A name that meets another tag of the call before its close is dropped.
                end, tag = self._next_tag(
                    syntax.key_close, syntax.value_close.strip(), *syntax.argument_tags
                )
                if tag is None:
                    # The end of a name too long is enough to drop it.
                    kept = MAX_NAME_LENGTH + len(syntax.key_close)
                    self.pending = self.pending[-kept:]
                    break
                if tag != syntax.key_close:
                    self.state = "arguments"
                    continue
                name = self.pending[:end] if end <= MAX_NAME_LENGTH else ""
                self.pending = self.pending[end + len(tag) :]
                self._begin_parameter(name, events)
                continue
            if self.state == "value":
                if (
                    not self.value_started
                    and len(self.pending) < len(syntax.value_open)
                    and syntax.value_open.startswith(self.pending)
                ):
                    break
                start, tag = self._next_tag(*syntax.value_ends)
                if tag is None:
                    held = hold_partial(self.pending, *syntax.value_ends)[1]
                    self._put_value(
                        self.pending[: len(self.pending) - len(held)], events
                    )
                    self.pending = held
                    break
                self._end_parameter(self.pending[:start], events)
                # The tag after the close, if any, stays for the arguments to read.
                closes = (each for each in syntax.value_closes if tag.startswith(each))
                self.pending = self.pending[start + len(next(closes, "")) :]
                continue
            if self.state == "closing":
                # The close of the arguments' block, if any, and the call's own close may follow.
                rest = self.pending.lstrip(NAME_SPACE)
                block = syntax.block_close
                if block and rest.startswith(block):
                    self.pending = rest[len(block) :]
                    continue
                if rest.startswith(syntax.call_close):
                    self.pending = rest[len(syntax.call_close) :]
                elif syntax.call_close.startswith(rest) or (
                    block and block.startswith(rest)
                ):
                    break
                self.state = "content"
        if self.rejected_call is not None and self.state == "content":
            self._settle_rejected(events)
        return events

    @property
    def in_call(self):
        """Whether the output so far ends inside a call, past its opening."""
        return self.state in (
            "name",
            "header",
            "invoke",
            "arguments",
            "parameter",
            "value",
            "body_open",
            "body_prefix",
            "body_arguments",
            "body",
        )

    def finish(self, incomplete):
        """The content and calls of the output, and the events still owed. Cut output drops a
        held call and ends a streamed one incomplete; other output closes its open call."""
        events = []
        cut_call = incomplete and self.in_call
        streamed_cut = None
        if cut_call:
            self.rejections.append("cut")
            if self.call_streams:
                # What was streamed cannot be retracted: the call ends incomplete.
                streamed_cut = {
                    "id": self.call_id,
                    "type": "function",
                    "function": {
                        "name": self.function_name,
                        "arguments": "".join(self.argument_fragments),
                    },
                }
                self.cut_call = self.call_id
            self.pending = ""
            self.state = "content"
            self.call_id = self.function_name = self.written_name = self.call_start = (
                None
            )
            self.call_streams = False
            self.argument_fragments = []
        if not incomplete:
            if self.state == "name":
                # Output that ends in a call's name ends the name there.
                name, self.pending = self.pending, ""
                self._begin_call(name, events)
            if self.state == "header":
                # Output that ends before the call's block opens holds none.
                self._not_a_call(self.written_name, events)
            if self.state == "invoke":
                self._open_arguments(events)
            if self.state == "value":
                self.pending = ""
                self._end_parameter("", events)
            if self.state in ("arguments", "parameter"):
                self.pending = ""
                self._finish_call(events)
            if self.state == "body_open" and not self.written_name:
                self._not_a_call("", events)
            if self.state in ("body_open", "body_prefix", "body_arguments", "body"):
                text, self.pending = self.pending, ""
                if self.state in ("body_open", "body_prefix"):
                    text = ""
                self._end_body(text, events)
        if self.state == "closing":
            self.pending = ""
            self.state = "content"
        if self.rejected_call is not None:
            self._settle_rejected(events)
        if (
            self.state in ("content", "output", "json")
            and self.pending
            and not (
                incomplete
                and any(tag.startswith(self.pending) for tag in self.text_tags)
            )
        ):
            if self.reasoning:
                self._emit_text(self.pending, events)
            else:
                self.content_fragments.append(self.pending)
        elif self.closed_calls or cut_call:
            # Whitespace held after the last text only framed the calls.
            del self.content_fragments[self.streamed_count :]
        self.pending = ""
        calls = list(self.closed_calls)
        if streamed_cut is not None:
            calls.append(streamed_cut)
        streamed = self._streamed_content()
        content = (
            streamed
            if (calls or cut_call) and incomplete
            else "".join(self.content_fragments)
        )
        if unsent := content[len(streamed) :]:
            events.append(("content", unsent))
        return content, calls, events


# Where a call ends does not depend on the tools it may name.
_NO_TOOLS = ToolPolicy(
    schemas={}, required=False, parallel=True, strict=frozenset(), constrained=False
)


def read_call(texts, syntax, think_close):
    """How many of `texts`, the texts of the tokens from a call's opening in the
    reasoning on, are the call's, and whether the reasoning goes on after it."""
    projector = StreamingToolCallProjector(
        _NO_TOOLS, "", syntax=syntax, think_close=think_close
    )
    projector.reasoning = True
    count, closed = 0, None
    for count, text in enumerate(texts, 1):
        projector.put(text)
        if projector.state == "closing":
            # Its arguments' close, after which its own may follow.
            closed = closed or count
        elif projector.state == "content" and (
            projector.closed_calls or not projector.reasoning
        ):
            if closed and text != syntax.call_close:
                count = closed
            return count, projector.reasoning
    return count, True


# Why a call was not returned whole. Naming an unknown tool is no reason: a client answers
# such a call with an error and the model goes on, while text in its place ends the turn.
REJECTED_CALL_REASONS = ("invalid_arguments", "cut")
_REJECTED_CALL_WORDS = {
    "invalid_arguments": "arguments not a JSON object",
    "cut": "cut before its close",
}


class RejectedCalls:
    def __init__(self):
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(REJECTED_CALL_REASONS, 0)

    def add(self, reasons):
        with self._lock:
            for reason in reasons:
                self._counts[reason] += 1

    def stats(self):
        with self._lock:
            return dict(self._counts)


class KeywordCounts:
    """How many best-effort answers left out each keyword the grammar does not enforce."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counts = {}

    def add(self, keywords):
        with self._lock:
            for keyword in keywords:
                self._counts[keyword] = self._counts.get(keyword, 0) + 1

    def stats(self):
        with self._lock:
            return dict(self._counts)


def rejected_calls_line(reasons):
    """The part of a log line that says which calls were not returned."""
    counts = {reason: reasons.count(reason) for reason in REJECTED_CALL_REASONS}
    return " · ".join(
        f"{count} {_REJECTED_CALL_WORDS[reason]}"
        for reason, count in counts.items()
        if count
    )


def argument_deltas(arguments):
    # Bounds each SSE frame. Callers must keep the order.
    for offset in range(0, len(arguments), TOOL_ARGUMENT_DELTA_CHARS):
        yield arguments[offset : offset + TOOL_ARGUMENT_DELTA_CHARS]


@dataclass(slots=True)
class Block:
    """One block of output: the reasoning, a run of text or a tool call."""

    kind: str  # "reasoning", "text", "tool" or, in Responses alone, "compaction"
    # The text streamed into the block, or a call's argument fragments.
    parts: list[str]
    call_id: str | None = None
    name: str | None = None
    # "completed" or "incomplete" once the block closes.
    status: str = "in_progress"

    @property
    def text(self):
        return "".join(self.parts)


class BlockSequencer:
    """Output as blocks in order, one open at a time; each callback receives a block and
    its position. The break between two messages' texts begins no block."""

    def __init__(self, on_open=None, on_delta=None, on_close=None, chat_format=None):
        self.on_open = on_open
        self.on_delta = on_delta
        self.on_close = on_close
        self.text_break = "" if chat_format is None else chat_format.text_break
        self.blocks = []
        self.open = None

    def _start(self, block):
        self._close("completed")
        self.blocks.append(block)
        self.open = block
        if self.on_open is not None:
            self.on_open(len(self.blocks) - 1, block)

    def _append(self, text):
        self.open.parts.append(text)
        if self.on_delta is not None:
            self.on_delta(len(self.blocks) - 1, self.open, text)

    def _close(self, status):
        block, self.open = self.open, None
        if block is None:
            return
        block.status = status
        if self.on_close is not None:
            self.on_close(len(self.blocks) - 1, block)

    def text(self, field, text):
        """Collected text, in field "reasoning_content" or "content"."""
        kind = "reasoning" if field == "reasoning_content" else "text"
        if self.open is None or self.open.kind != kind:
            self._start(Block(kind, []))
            if kind == "text" and self.text_break:
                text = text.removeprefix(self.text_break)
        if text:
            self._append(text)

    def tool(self, delta):
        """A projected tool delta: a call's header or its arguments."""
        function = delta["function"]
        if "name" in function:
            self._start(Block("tool", [], call_id=delta["id"], name=function["name"]))
        if arguments := function.get("arguments"):
            self._append(arguments)

    def finish(self, incomplete, reasoning_open):
        """Close the open block, and add an empty text block if there is no text and no call."""
        if self.open is not None:
            cut = incomplete and (self.open.kind != "reasoning" or reasoning_open)
            self._close("incomplete" if cut else "completed")
        if all(block.kind == "reasoning" for block in self.blocks):
            self._start(Block("text", []))
            self._close("incomplete" if incomplete else "completed")
        return self.blocks


def _validate(validator, value):
    try:
        validator.validate(value)
    except AttributeError as error:
        # referencing's draft 3 crawls the keys of an extends object as schemas.
        raise SchemaEvaluationError(
            "schema reference could not be evaluated"
        ) from error


def validate_response_content(content, validator):
    if validator is None:
        return
    try:
        value = json_codec.loads(content)
        _validate(validator, value)
    except SchemaEvaluationError as error:
        raise APIError(500, str(error), "output_validation_failed") from error
    except (ValueError, ValidationError, Unresolvable, RecursionError) as error:
        raise APIError(
            500,
            f"model returned invalid structured output: {error}",
            "invalid_model_output",
        ) from error
