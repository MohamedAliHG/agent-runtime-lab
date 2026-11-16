"""Message types: one class per kind, so invalid combinations can't be built."""

import dataclasses

import pytest

from agentruntimelab.messages import (
    AssistantMessage,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)


def test_assistant_message_defaults_to_text_only() -> None:
    msg = AssistantMessage("hello")

    assert msg.content == "hello"
    assert msg.tool_calls == ()


def test_assistant_message_can_request_tools_without_text() -> None:
    call = ToolCall(id="call_1", name="multiply", arguments={"a": 2, "b": 3})

    msg = AssistantMessage(tool_calls=(call,))

    assert msg.content == ""
    assert msg.tool_calls[0].name == "multiply"
    assert msg.tool_calls[0].arguments == {"a": 2, "b": 3}


def test_tool_result_links_to_its_call_and_defaults_to_success() -> None:
    result = ToolResultMessage(call_id="call_1", name="multiply", content="6")

    assert result.call_id == "call_1"
    assert result.is_error is False


def test_user_messages_cannot_carry_tool_calls() -> None:
    """The invalid state 'a user requesting a tool' is unrepresentable."""
    with pytest.raises(TypeError):
        UserMessage("hi", tool_calls=())  # type: ignore[call-arg]


def test_kinds_are_distinct_even_with_equal_text() -> None:
    user: object = UserMessage("same")  # widen: mypy knows these types never compare equal
    assert user != AssistantMessage("same")


@pytest.mark.parametrize(
    "msg",
    [
        UserMessage("hi"),
        AssistantMessage("hi"),
        ToolResultMessage(call_id="c", name="t", content="x"),
        ToolCall(id="c", name="t", arguments={}),
    ],
)
def test_all_message_types_are_immutable(msg: object) -> None:
    field_name = dataclasses.fields(msg)[0].name  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(msg, field_name, "changed")
