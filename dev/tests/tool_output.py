"""Tool-call grammars and output as a request produces them, for tests:
from the projector's events to the reasoning, text and calls each API
returns where a server whose model writes a text one character per token
answers a request that offers the weather tool."""

import json

from dev.tests.server_fixtures import (
    FakeRuntime,
    FakeTokenizer,
    Harness,
    Plan,
    byte_backend,
    stream_events,
)
from server import output as model_output
from server import tool_schema
from server.chat_format import QWEN_XML


def argument_grammar(schema, syntax=QWEN_XML):
    """The argument grammar of a strict tool whose parameters are `schema`,
    framed within a request's budget as ToolPolicy frames it, in `syntax`'s
    tags (Qwen's unless a test passes another)."""
    policy = tool_schema.ToolPolicy(
        schemas={"tool": schema},
        required=False,
        parallel=True,
        strict=frozenset({"tool"}),
        constrained=True,
    )
    return tool_schema._argument_grammar(policy.argument_schemas["tool"], syntax)


def tool_policy(schemas):
    """The policy of a request that offers each tool named in `schemas` with
    its parameter schema."""
    tools = [
        {"type": "function", "function": {"name": name, "parameters": schema}}
        for name, schema in schemas.items()
    ]
    return tool_schema.normalize_tools(tools, "auto", True)[1]


def put(projector, text, size=None):
    """The events of putting `text` into `projector`, whole or in chunks of
    `size` characters."""
    size = size or len(text) or 1
    events = []
    for offset in range(0, len(text), size):
        events += projector.put(text[offset : offset + size])
    return events


def project(
    text, policy, request_id="test", incomplete=False, size=None, syntax=QWEN_XML
):
    """Project `text` as a request does, whole or in chunks of `size`
    characters, with its calls in `syntax`'s layout (Qwen's unless a test
    passes another), and finish it. Returns the content, the calls and the
    events, those the finish still owed last."""
    projector = model_output.StreamingToolCallProjector(
        policy, request_id, syntax=syntax
    )
    events = put(projector, text, size)
    content, calls, owed = projector.finish(incomplete)
    return content, calls, events + owed


def streamed_text(events):
    return "".join(value for kind, value in events if kind == "content")


def streamed_arguments(events):
    return "".join(
        value["function"].get("arguments", "")
        for kind, value in events
        if kind == "tool"
    )


SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
TOOL = {"type": "function", "function": {"name": "weather", "parameters": SCHEMA}}


def weather_call(city):
    return (
        "<tool_call>\n<function=weather>\n<parameter=city>\n"
        f"{city}\n</parameter>\n</function>\n</tool_call>"
    )


PARIS, ROME = weather_call("Paris"), weather_call("Rome")


def character_tokenizer(text):
    """A tokenizer with one token per character of `text`, and the token of
    each character."""
    tokenizer = FakeTokenizer()
    tokenizer.fragments = dict(enumerate(dict.fromkeys(text), 1))
    tokenizer.backend_tokenizer = byte_backend(tokenizer.fragments)
    return tokenizer, {value: key for key, value in tokenizer.fragments.items()}


def character_harness(text, reason="stop"):
    """A server whose model writes `text`, one character per token."""
    tokenizer, token_ids = character_tokenizer(text)
    return Harness(
        FakeRuntime(Plan([[token_ids[char]] for char in text], reason=reason)),
        tokenizer=tokenizer,
        max_context=8192,
    )


def weather_request(path, stream, thinking):
    """A request to `path` that offers the weather tool."""
    effort = "high" if thinking else "none"
    body = {"model": "test-model", "stream": stream}
    if path == "/v1/responses":
        return body | {
            "input": "Paris",
            "reasoning": {"effort": effort},
            "tools": [{"type": "function", **TOOL["function"]}],
        }
    body |= {"messages": [{"role": "user", "content": "Paris"}], "max_tokens": 4096}
    if path == "/v1/messages":
        return body | {
            "thinking": {"type": "enabled", "budget_tokens": 2048}
            if thinking
            else {"type": "disabled"},
            "tools": [{"name": "weather", "input_schema": SCHEMA}],
        }
    return body | {"reasoning_effort": effort, "tools": [TOOL]}


def respond(path, text, stream, thinking, reason="stop"):
    """The status and body of the response to a weather request whose model
    writes `text`, one character per token."""
    harness = character_harness(text, reason)
    try:
        status, _, payload = harness.request(
            "POST", path, weather_request(path, stream, thinking)
        )
    finally:
        harness.close()
    return status, payload


def append_run(items, kind, value):
    if items and items[-1][0] == kind:
        items[-1] = (kind, items[-1][1] + value)
    else:
        items.append((kind, value))


def chat_output(payload, stream):
    """The reasoning, text and call arguments of a chat completion, in
    stream order when it streams, and its finish reason."""
    if not stream:
        choice = json.loads(payload)["choices"][0]
        message = choice["message"]
        items = [
            (kind, message[field])
            for kind, field in (("reasoning", "reasoning_content"), ("text", "content"))
            if message.get(field)
        ]
        for call in message.get("tool_calls", []):
            items.append(("call", call["function"]["arguments"]))
        return items, choice["finish_reason"]
    items, finish = [], None
    for chunk in stream_events(payload):
        for choice in chunk["choices"]:
            delta = choice["delta"]
            for kind, field in (
                ("reasoning", "reasoning_content"),
                ("text", "content"),
            ):
                if delta.get(field):
                    append_run(items, kind, delta[field])
            for call in delta.get("tool_calls", []):
                if "name" in call["function"]:
                    items.append(("call", ""))
                append_run(items, "call", call["function"].get("arguments", ""))
            finish = choice.get("finish_reason") or finish
    return items, finish


def responses_output(payload, stream):
    """The reasoning, text and call arguments of a response in output
    order, and its status; a stream's are those its last event reports."""
    response = stream_events(payload)[-1]["response"] if stream else json.loads(payload)
    items = []
    for item in response["output"]:
        if item["type"] == "function_call":
            items.append(("call", item["arguments"]))
        else:
            kind = "reasoning" if item["type"] == "reasoning" else "text"
            items.append((kind, item["content"][0]["text"]))
    return items, response["status"]


def messages_output(payload, stream):
    """The thinking, text and tool input of a message in block order, and
    its stop reason."""
    kinds = {"thinking": "reasoning", "text": "text", "tool_use": "call"}
    if not stream:
        message = json.loads(payload)
        items = []
        for block in message["content"]:
            value = (
                json.dumps(block["input"], separators=(",", ":"))
                if block["type"] == "tool_use"
                else block[block["type"]]
            )
            items.append((kinds[block["type"]], value))
        return items, message["stop_reason"]
    fields = {
        "thinking_delta": "thinking",
        "text_delta": "text",
        "input_json_delta": "partial_json",
    }
    items, stop = [], None
    for event in stream_events(payload):
        if event["type"] == "content_block_start":
            items.append((kinds[event["content_block"]["type"]], ""))
        elif event["type"] == "content_block_delta":
            field = fields.get(event["delta"]["type"])
            if field is not None:
                items[-1] = (items[-1][0], items[-1][1] + event["delta"][field])
        elif event["type"] == "message_delta":
            stop = event["delta"]["stop_reason"]
    return items, stop


def output(path, payload, stream):
    """The output items of a response, in order, and how it ended."""
    read = {
        "/v1/chat/completions": chat_output,
        "/v1/messages": messages_output,
        "/v1/responses": responses_output,
    }[path]
    return read(payload, stream)
