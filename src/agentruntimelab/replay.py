"""Replay:  re-run a recorded run offline, with the model's answers taken from its log"""

from collections.abc import Iterable

from agentruntimelab.events import (
    Event,
    ModelCallFailed,
    ModelCallFinished,
    TurnFailed,
    TurnStarted,
)
from agentruntimelab.messages import ModelResponse
from agentruntimelab.model import ModelError, ScriptedModel


def replay_model(events: Iterable[Event]) -> ScriptedModel:
    """A model that answers, in order, exactly what the recorded model answered.

    Only the model is frozen: tools run again for real. Raises ValueError for a log
    that can't be reproduced faithfully (a turn that ended in anything but a
    ModelError, such as a crash in the provider or a Ctrl-C)."""

    script: list[ModelResponse | Exception] = []
    for event in events:
        match event:
            case ModelCallFinished(response=response):
                script.append(response)
            case TurnFailed(error_type=error_type) if error_type != "ModelError":
                raise ValueError(f"Cannot replay a turn that failed with {error_type}.")
            case ModelCallFailed(error_type="ModelError") as failed:
                script.append(
                    ModelError(
                        failed.message, failed.status_code, failed.retryable, failed.retry_after
                    )
                )
    return ScriptedModel(script)


def recorded_inputs(events: Iterable[Event]) -> list[str]:
    """The user's messages, in order, including turns that failed."""
    return [event.message.content for event in events if isinstance(event, TurnStarted)]
