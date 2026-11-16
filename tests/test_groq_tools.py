"""GroqProvider tool calling: our tool types <-> Groq's OpenAI-compatible JSON.

Shapes follow Groq's local tool calling docs: tools as {"type": "function", ...},
tool_calls[].function.arguments as a JSON *string*, finish_reason "tool_calls",
and results sent back as {"role": "tool", "tool_call_id", "name", "content"}.
"""

import json
import os
from typing import Any

import httpx
import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelError
from agentruntimelab.providers.groq import GroqProvider
from agentruntimelab.tools import Tool, ToolSpec

MULTIPLY_SPEC = ToolSpec(
    name="multiply",
    description="Multiply two numbers.",
    parameters={
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    },
)


def wire_tool_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def tool_calls_body(*tool_calls: dict[str, Any]) -> dict[str, Any]:
    """Groq's documented tool-call response: note there is no "content" key at all."""
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "tool_calls": list(tool_calls)},
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 90, "completion_tokens": 20},
    }


def text_body(content: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 8},
    }


class RecordingTransport:
    """Replays response bodies in order and records every request body sent."""

    def __init__(self, *bodies: dict[str, Any]) -> None:
        self._bodies = list(bodies)
        self.sent: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(json.loads(request.content))
        return httpx.Response(200, json=self._bodies.pop(0))


def make_provider(transport: RecordingTransport) -> GroqProvider:
    client = httpx.Client(transport=httpx.MockTransport(transport))
    return GroqProvider(api_key="test-key", model="test-model", client=client)


# --- request: our types -> Groq JSON ---------------------------------------------


def test_tool_specs_are_sent_as_function_tools() -> None:
    transport = RecordingTransport(text_body("ok"))

    make_provider(transport).complete(None, [UserMessage("hi")], [MULTIPLY_SPEC])

    assert transport.sent[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "multiply",
                "description": "Multiply two numbers.",
                "parameters": MULTIPLY_SPEC.parameters,
            },
        }
    ]


def test_no_tools_key_when_no_tools_are_offered() -> None:
    transport = RecordingTransport(text_body("ok"))

    make_provider(transport).complete(None, [UserMessage("hi")])

    assert "tools" not in transport.sent[0]


def test_assistant_tool_calls_are_sent_back_with_arguments_as_a_json_string() -> None:
    transport = RecordingTransport(text_body("ok"))
    call = ToolCall(id="call_1", name="multiply", arguments={"a": 2, "b": 3})
    history: list[Message] = [UserMessage("2x3?"), AssistantMessage(tool_calls=(call,))]

    make_provider(transport).complete(None, history, [MULTIPLY_SPEC])

    sent = transport.sent[0]["messages"][1]
    assert sent["role"] == "assistant"
    assert len(sent["tool_calls"]) == 1
    wire_call = sent["tool_calls"][0]
    assert wire_call["id"] == "call_1"
    assert wire_call["type"] == "function"
    assert wire_call["function"]["name"] == "multiply"
    assert isinstance(wire_call["function"]["arguments"], str)
    assert json.loads(wire_call["function"]["arguments"]) == {"a": 2, "b": 3}


def test_tool_results_are_sent_as_tool_role_messages() -> None:
    transport = RecordingTransport(text_body("ok"))
    call = ToolCall(id="call_1", name="multiply", arguments={"a": 2, "b": 3})
    history: list[Message] = [
        UserMessage("2x3?"),
        AssistantMessage(tool_calls=(call,)),
        ToolResultMessage(call_id="call_1", name="multiply", content="6"),
    ]

    make_provider(transport).complete(None, history, [MULTIPLY_SPEC])

    assert transport.sent[0]["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "multiply",
        "content": "6",
    }


def test_error_results_are_marked_in_the_content() -> None:
    """The wire format has no is_error field, so the adapter must encode it."""
    transport = RecordingTransport(text_body("ok"))
    call = ToolCall(id="call_1", name="read_file", arguments={"path": "x"})
    history: list[Message] = [
        UserMessage("read x"),
        AssistantMessage(tool_calls=(call,)),
        ToolResultMessage(
            call_id="call_1", name="read_file", content="FileNotFoundError: x", is_error=True
        ),
    ]

    make_provider(transport).complete(None, history, [])

    content = json.loads(transport.sent[0]["messages"][2]["content"])
    assert content == {"is_error": True, "error": "FileNotFoundError: x"}


# --- response: Groq JSON -> our types --------------------------------------------


def test_tool_call_response_is_parsed() -> None:
    transport = RecordingTransport(
        tool_calls_body(wire_tool_call("call_d5wg", "multiply", '{"a": 1847, "b": 293}'))
    )

    response = make_provider(transport).complete(None, [UserMessage("?")], [MULTIPLY_SPEC])

    assert response.stop_reason == "tool_use"
    assert response.message == AssistantMessage(
        content="",
        tool_calls=(ToolCall(id="call_d5wg", name="multiply", arguments={"a": 1847, "b": 293}),),
    )
    assert response.usage == Usage(90, 20)


def test_parallel_tool_calls_are_parsed_in_order() -> None:
    transport = RecordingTransport(
        tool_calls_body(
            wire_tool_call("c1", "multiply", '{"a": 2, "b": 3}'),
            wire_tool_call("c2", "multiply", '{"a": 4, "b": 5}'),
        )
    )

    response = make_provider(transport).complete(None, [UserMessage("?")], [MULTIPLY_SPEC])

    assert [c.id for c in response.message.tool_calls] == ["c1", "c2"]


@pytest.mark.parametrize(
    "arguments",
    [
        "{'a': 2}",  # not JSON (Python dict syntax)
        "[2, 3]",  # JSON, but not an object
        '"2 and 3"',  # JSON, but a string
    ],
)
def test_invalid_tool_arguments_become_model_error(arguments: str) -> None:
    transport = RecordingTransport(tool_calls_body(wire_tool_call("c1", "multiply", arguments)))

    with pytest.raises(ModelError):
        make_provider(transport).complete(None, [UserMessage("?")], [MULTIPLY_SPEC])


# --- integration: Agent + GroqProvider over a fake network ------------------------


def test_agent_tool_loop_round_trips_through_groq_json() -> None:
    transport = RecordingTransport(
        tool_calls_body(wire_tool_call("call_1", "multiply", '{"a": 1847, "b": 293}')),
        text_body("1847 x 293 = 541171"),
    )
    multiply = Tool(spec=MULTIPLY_SPEC, function=lambda a, b: str(a * b))
    agent = Agent(make_provider(transport), tools=[multiply])

    result = agent.send("What's 1847 x 293?")

    assert result.text == "1847 x 293 = 541171"
    assert result.usage == Usage(210, 28)
    second_request = transport.sent[1]["messages"]
    assert [m["role"] for m in second_request] == ["user", "assistant", "tool"]
    assert second_request[1]["tool_calls"][0]["id"] == second_request[2]["tool_call_id"]
    assert second_request[2]["content"] == "541171"


# --- live (opt-in) ---------------------------------------------------------------


@pytest.mark.skipif("GROQ_API_KEY" not in os.environ, reason="GROQ_API_KEY not set")
def test_live_agent_uses_a_tool() -> None:
    """Uses a tool whose answer the model cannot know or guess."""
    calls: list[str] = []

    def get_secret_number() -> str:
        calls.append("called")
        return "7431"

    secret = Tool(
        spec=ToolSpec(
            name="get_secret_number",
            description="Return today's secret number. It cannot be known any other way.",
            parameters={"type": "object", "properties": {}},
        ),
        function=get_secret_number,
    )
    provider = GroqProvider(
        api_key=os.environ["GROQ_API_KEY"],
        model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
        max_tokens=1024,
    )
    agent = Agent(provider, tools=[secret], max_steps=4)

    result = agent.send("What is today's secret number? Use your tool.")

    assert calls, "the model never called the tool"
    assert result.stop_reason == "end_turn"
    assert "7431" in result.text
