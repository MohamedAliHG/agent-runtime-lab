import dataclasses

import pytest

from agentruntimelab.messages import Message, ModelResponse, Usage
from agentruntimelab.model import ModelError, ModelProvider, ModelRequest, ScriptedModel


def reply(text: str, input_tokens: int = 1, output_tokens: int = 1) -> ModelResponse:
    return ModelResponse(
        message=Message("assistant", text),
        usage=Usage(input_tokens, output_tokens),
        stop_reason="end_turn",
    )


# --- value types -------------------------------------------------------------


def test_usage_adds_fieldwise() -> None:
    assert Usage(3, 4) + Usage(10, 20) == Usage(13, 24)


def test_messages_are_immutable() -> None:
    msg = Message("user", "hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        msg.content = "changed"  # type: ignore[misc]


def test_model_error_carries_optional_status_code() -> None:
    assert ModelError("rate limited", status_code=429).status_code == 429
    assert ModelError("connection reset").status_code is None


# --- ModelProvider contract ---------------------------------------------------


def test_model_provider_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        ModelProvider()  # type: ignore[abstract]


def test_provider_missing_complete_cannot_be_instantiated() -> None:
    class Incomplete(ModelProvider):
        pass

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]


# --- ScriptedModel ------------------------------------------------------------


def test_scripted_model_is_a_model_provider() -> None:
    assert isinstance(ScriptedModel([]), ModelProvider)


def test_returns_scripted_responses_in_order() -> None:
    model = ScriptedModel([reply("one"), reply("two")])
    history = [Message("user", "q")]

    assert model.complete(None, history).message.content == "one"
    assert model.complete(None, history).message.content == "two"


def test_records_every_request() -> None:
    model = ScriptedModel([reply("a"), reply("b")])

    model.complete("be terse", [Message("user", "first")])
    model.complete(None, [Message("user", "first"), Message("assistant", "a")])

    assert model.requests == [
        ModelRequest("be terse", (Message("user", "first"),)),
        ModelRequest(None, (Message("user", "first"), Message("assistant", "a"))),
    ]


def test_recorded_request_is_a_snapshot_not_a_reference() -> None:
    """If the caller mutates its list after the call, the record must not change."""
    model = ScriptedModel([reply("a")])
    messages = [Message("user", "first")]

    model.complete(None, messages)
    messages.append(Message("user", "sneaky"))

    assert model.requests[0].messages == (Message("user", "first"),)


def test_raises_scripted_exceptions_and_still_records_the_request() -> None:
    model = ScriptedModel([ModelError("boom", status_code=500)])

    with pytest.raises(ModelError, match="boom"):
        model.complete(None, [Message("user", "q")])

    assert len(model.requests) == 1


def test_exhausted_script_fails_loudly() -> None:
    model = ScriptedModel([reply("only one")])
    model.complete(None, [Message("user", "q")])

    with pytest.raises(RuntimeError):
        model.complete(None, [Message("user", "q again")])
