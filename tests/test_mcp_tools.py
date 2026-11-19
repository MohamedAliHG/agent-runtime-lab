"""MCP tools contract: a server's tools become ordinary Tools.

    with McpServer.start(command) as server:
        agent = Agent(model, tools=server.tools())

- tools() lists every tool, across pages. Each becomes a Tool whose spec is the
  server's name, description and input schema, and whose function calls the server.
- A call returns the text of the result: text blocks joined, other content named.
- Failures are observations for the model (execute_tool_call turns them into
  is_error results), but they stay distinguishable:
    McpToolError     the tool ran and failed (isError)
    McpNoReplyError  sent, no usable reply: it may or may not have taken effect
    McpError         refused by the server, or the server isn't running
- The server's hints (readOnlyHint, idempotentHint) are untrusted by default:
  idempotent=False unless tools(trust_hints=True).
- The agent needs no change: MCP tools go through the same loop and the same log.
"""

import os
import sys
from pathlib import Path

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.events import ToolCallFinished
from agentruntimelab.mcp import McpError, McpNoReplyError, McpServer, McpToolError
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
)
from agentruntimelab.model import ScriptedModel
from agentruntimelab.tools import Tool, ToolSpec, execute_tool_call

FAKE = Path(__file__).with_name("fake_mcp_server.py")
NAMES = ["add", "shout", "picture", "fail", "crash"]


def start() -> McpServer:
    return McpServer.start([sys.executable, str(FAKE)], timeout=10)


def by_name(tools: list[Tool]) -> dict[str, Tool]:
    return {tool.spec.name: tool for tool in tools}


def call(call_id: str, name: str, **arguments: object) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=dict(arguments))


# --- listing ------------------------------------------------------------------------


def test_tools_lists_every_tool_across_pages() -> None:
    """The fake serves two tools per page: five tools take three tools/list requests."""
    with start() as server:
        tools = server.tools()

    assert [tool.spec.name for tool in tools] == NAMES


def test_a_tool_spec_is_the_servers_name_description_and_input_schema() -> None:
    with start() as server:
        add = by_name(server.tools())["add"]

    assert add.spec == ToolSpec(
        name="add",
        description="Add two numbers.",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
    )


# --- calling ------------------------------------------------------------------------


def test_calling_a_tool_runs_it_on_the_server() -> None:
    with start() as server:
        result = execute_tool_call(call("c1", "add", a=2, b=3), by_name(server.tools()))

    assert result == ToolResultMessage(call_id="c1", name="add", content="5")


def test_each_tool_calls_its_own_server_tool() -> None:
    with start() as server:
        tools = by_name(server.tools())
        results = [tools["shout"].function(text="hi"), tools["add"].function(a=1, b=1)]

    assert results == ["HI", "2"]


def test_text_blocks_are_kept_and_other_content_is_only_named() -> None:
    with start() as server:
        caption = by_name(server.tools())["picture"].function()

    assert caption == "a cat\n[image content omitted]"


# --- failures: observations for the model, distinguishable in the log ---------------


def test_a_tool_that_fails_raises_mcp_tool_error() -> None:
    with start() as server:
        tools = by_name(server.tools())
        with pytest.raises(McpToolError, match="it failed"):
            tools["fail"].function()
        result = execute_tool_call(call("c1", "fail"), tools)

    assert result.is_error
    assert result.content == "McpToolError: it failed"


def test_a_call_the_server_refuses_is_an_mcp_error_not_an_unknown_outcome() -> None:
    """A JSON-RPC error response means the server did not run the call."""
    with start() as server, pytest.raises(McpError) as raised:
        server.call_tool("teleport", {})

    assert raised.value.code == -32602
    assert not isinstance(raised.value, McpNoReplyError)


def test_a_server_that_dies_mid_call_leaves_the_outcome_unknown() -> None:
    with start() as server:
        tools = by_name(server.tools())
        result = execute_tool_call(call("c1", "crash"), tools)

    assert result.is_error
    assert result.content.startswith("McpNoReplyError:")
    assert "may or may not have taken effect" in result.content


def test_a_call_after_the_server_died_is_refused_not_unknown() -> None:
    """Nothing was sent, so nothing can have taken effect."""
    with start() as server:
        tools = by_name(server.tools())
        with pytest.raises(McpNoReplyError):
            tools["crash"].function()
        with pytest.raises(McpError) as raised:
            tools["add"].function(a=1, b=2)

    assert not isinstance(raised.value, McpNoReplyError)


# --- hints --------------------------------------------------------------------------


def test_the_servers_hints_are_not_trusted_by_default() -> None:
    with start() as server:
        tools = server.tools()

    assert [tool.idempotent for tool in tools] == [False] * len(NAMES)


def test_trusted_hints_make_read_only_and_idempotent_tools_safe_to_repeat() -> None:
    with start() as server:
        tools = by_name(server.tools(trust_hints=True))

    assert {name: tool.idempotent for name, tool in tools.items()} == {
        "add": True,  # readOnlyHint: changes nothing
        "shout": True,  # idempotentHint
        "picture": False,  # no hints: assume the worst
        "fail": False,
        "crash": False,  # destructiveHint
    }


# --- an agent using MCP tools: no change to the core --------------------------------


def asks(*tool_calls: ToolCall) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=tool_calls), Usage(1, 1), "tool_use")


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(1, 1), "end_turn")


def test_an_agent_uses_mcp_tools_like_any_other() -> None:
    model = ScriptedModel([asks(call("c1", "add", a=2, b=3)), reply("2 + 3 = 5")])
    with start() as server:
        agent = Agent(model, tools=server.tools())
        result = agent.send("2 + 3?")

    assert result.text == "2 + 3 = 5"
    assert [spec.name for spec in model.requests[0].tools] == NAMES
    assert model.requests[1].messages[-1] == ToolResultMessage(
        call_id="c1", name="add", content="5"
    )


def test_a_server_crash_mid_turn_is_an_observation_and_the_turn_goes_on() -> None:
    model = ScriptedModel([asks(call("c1", "crash")), reply("The server crashed; not sure.")])
    with start() as server:
        agent = Agent(model, tools=server.tools())
        result = agent.send("do the risky thing")

    assert result.stop_reason == "end_turn"
    finished = [e for e in agent.log.events if isinstance(e, ToolCallFinished)]
    assert finished[0].result.is_error
    assert "may or may not have taken effect" in finished[0].result.content


# --- a real server (opt-in: downloads and runs mcp-server-time with uvx) -----------


@pytest.mark.skipif(os.environ.get("MCP_LIVE") != "1", reason="set MCP_LIVE=1 to run")
def test_a_real_servers_tool_runs_and_its_hints_can_be_trusted() -> None:
    with McpServer.start(["uvx", "mcp-server-time"], timeout=120) as server:
        tools = by_name(server.tools(trust_hints=True))
        now = tools["get_current_time"].function(timezone="Europe/Paris")

    assert "Europe/Paris" in now
    assert tools["get_current_time"].idempotent  # it declares readOnlyHint
