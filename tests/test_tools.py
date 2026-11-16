"""execute_tool_call contract: one ToolCall in, exactly one ToolResultMessage out.

Tool failures are observations for the model, not exceptions for the caller
(M2 design D5). Only BaseExceptions such as KeyboardInterrupt escape.
"""

import dataclasses
from typing import Any

import pytest

from agentruntimelab.messages import ToolCall, ToolResultMessage
from agentruntimelab.tools import Tool, ToolSpec, execute_tool_call


def multiply(a: float, b: float) -> str:
    return str(a * b)


def broken(path: str) -> str:
    raise FileNotFoundError(f"No such file: {path}")


def interrupted() -> str:
    raise KeyboardInterrupt


def make_tool(name: str, function: object) -> Tool:
    spec = ToolSpec(name=name, description=f"The {name} tool.", parameters={"type": "object"})
    return Tool(spec=spec, function=function)  # type: ignore[arg-type]


TOOLS = {
    "multiply": make_tool("multiply", multiply),
    "read_file": make_tool("read_file", broken),
    "interrupted": make_tool("interrupted", interrupted),
}


def test_successful_call_returns_the_output_linked_to_the_call() -> None:
    call = ToolCall(id="call_1", name="multiply", arguments={"a": 6, "b": 7})

    result = execute_tool_call(call, TOOLS)

    assert result == ToolResultMessage(call_id="call_1", name="multiply", content="42")


def test_unknown_tool_becomes_an_error_result_listing_available_tools() -> None:
    call = ToolCall(id="call_2", name="delete_everything", arguments={})

    result = execute_tool_call(call, TOOLS)

    assert result.is_error
    assert result.call_id == "call_2"
    assert "delete_everything" in result.content
    assert "multiply" in result.content  # tells the model what it *can* call


def test_exception_in_tool_becomes_a_short_error_result() -> None:
    call = ToolCall(id="call_3", name="read_file", arguments={"path": "missing.txt"})

    result = execute_tool_call(call, TOOLS)

    assert result.is_error
    assert result.call_id == "call_3"
    assert result.name == "read_file"
    assert result.content == "FileNotFoundError: No such file: missing.txt"


@pytest.mark.parametrize(
    "arguments",
    [
        {"a": 6},  # missing a required argument
        {"a": 6, "b": 7, "c": 8},  # an argument the function doesn't take
    ],
)
def test_bad_arguments_from_the_model_become_error_results(arguments: dict[str, Any]) -> None:
    """Model-supplied arguments are untrusted; a mismatch is not a crash."""
    call = ToolCall(id="call_4", name="multiply", arguments=arguments)

    result = execute_tool_call(call, TOOLS)

    assert result.is_error
    assert result.content.startswith("TypeError:")


def test_keyboard_interrupt_is_not_swallowed() -> None:
    """Ctrl-C means 'stop', not 'let the model work around it'."""
    call = ToolCall(id="call_5", name="interrupted", arguments={})

    with pytest.raises(KeyboardInterrupt):
        execute_tool_call(call, TOOLS)


def test_tool_spec_carries_no_implementation() -> None:
    """The model may only ever see a description of a tool, never the function."""
    assert {f.name for f in dataclasses.fields(ToolSpec)} == {
        "name",
        "description",
        "parameters",
    }


def test_a_tool_is_not_idempotent_unless_it_says_so() -> None:
    """Re-running a call whose outcome is unknown must be opted into: assuming a
    tool is safe to repeat could send an email or charge a card twice."""
    assert TOOLS["multiply"].idempotent is False
    assert Tool(TOOLS["multiply"].spec, multiply, idempotent=True).idempotent is True
