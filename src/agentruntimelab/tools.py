"""Tools: What the model is told (ToolSpec) and what the harness runs (Tool)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from agentruntimelab.messages import ToolCall, ToolResultMessage


@dataclass(frozen=True)
class ToolSpec:
    """A specification of a tool, including its name, description, and parameters."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Tool:
    """A ToolSpec paired with the function the harness runs for it."""

    spec: ToolSpec
    function: Callable[..., str]
    # Safe to run twice: True lets the harness re-run a call whose outcome is unknown
    # (the process died while it ran). Harness policy: the model never sees it.
    idempotent: bool = False


def execute_tool_call(call: ToolCall, tools: Mapping[str, Tool]) -> ToolResultMessage:
    """Run one tool call and always return exactly one result for it.

    Failures become is_error results so the model can recover. Only
    BaseExceptions that aren't Exceptions (e.g. KeyboardInterrupt) propagate.
    """

    tool = tools.get(call.name)
    if tool is None:
        available_tools = ", ".join(sorted(tools)) or "none"
        return ToolResultMessage(
            call_id=call.id,
            name=call.name,
            is_error=True,
            content=f"Unknown tool '{call.name}'. Available tools: {available_tools}.",
        )
    try:
        output = tool.function(**call.arguments)
    except Exception as exc:
        return ToolResultMessage(
            call_id=call.id,
            name=call.name,
            is_error=True,
            content=f"{type(exc).__name__}: {exc}",
        )
    return ToolResultMessage(call_id=call.id, name=call.name, content=output)
