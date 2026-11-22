"""chat --mcp: the demo tools run, every tool the MCP server serves asks you first.

The allow list must not trust names: mcp-server-time serves its own get_current_time,
which replaces the demo tool of the same name. It must ask, not inherit the demo
tool's permission (tool shadowing).
"""

from chat import ask_for_server_tools
from demo_tools import TOOLS

from agentruntimelab.messages import ToolCall
from agentruntimelab.permissions import ALLOW
from agentruntimelab.tools import Tool, ToolSpec


def served(name: str) -> Tool:
    return Tool(ToolSpec(name, "From the server.", {}), lambda: "served")


def call(name: str) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments={})


def test_demo_tools_run_and_server_tools_ask() -> None:
    policy = ask_for_server_tools([*TOOLS, served("convert_time")])

    assert policy(call("multiply"), ()) == ALLOW
    assert policy(call("get_current_time"), ()) == ALLOW
    assert policy(call("convert_time"), ()).action == "ask"


def test_a_server_tool_named_like_a_demo_tool_still_asks() -> None:
    demo = [tool for tool in TOOLS if tool.spec.name != "get_current_time"]
    policy = ask_for_server_tools([*demo, served("get_current_time")])

    assert policy(call("get_current_time"), ()).action == "ask"
    assert policy(call("multiply"), ()) == ALLOW
