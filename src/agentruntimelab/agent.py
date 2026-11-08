"""The harness: the statful part that derives a stateless model"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agentruntimelab.messages import (
    Message,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelProvider
from agentruntimelab.tools import Tool, execute_tool_call

TurnStopReason = Literal["end_turn", "max_tokens", "max_steps", "other"]


@dataclass(frozen=True)
class TurnResult:
    """Everything one send() produced."""

    text: str
    stop_reason: TurnStopReason
    usage: Usage
    messages: tuple[Message, ...]  # all messages sent and received in this turn


class Agent:
    """Owns one conversation and runs the tool loop over a stateless model."""

    def __init__(
        self,
        model: ModelProvider,
        system_prompt: str | None = None,
        tools: Sequence[Tool] = (),
        max_steps: int = 10,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self._tools = {tool.spec.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("Tool names must be unique")

        self._tool_spec = tuple(tool.spec for tool in tools)
        self._max_steps = max_steps
        self._model = model
        self._system_prompt = system_prompt
        self._history: list[Message] = []
        self._total_usage = Usage()

    @property
    def history(self) -> tuple[Message, ...]:
        """The conversation history."""
        return tuple(self._history)

    @property
    def total_usage(self) -> Usage:
        """The total usage of the model."""
        return self._total_usage

    def send(self, text: str) -> TurnResult:
        """Run the loop until the model answers without tools, or max_steps is hit.

        History is committed one step at a time. A failure on the first model call
        leaves the agent unchanged; a later failure keeps the completed steps,
        because their tool calls really happened.
        """
        turn_start = len(self._history)
        turn_usage = Usage()
        pending: list[Message] = [UserMessage(content=text)]
        for _ in range(self._max_steps):
            response = self._model.complete(
                self._system_prompt, [*self._history, *pending], self._tool_spec
            )
            turn_usage += response.usage
            self._total_usage += response.usage
            reply = response.message

            if not reply.tool_calls:
                self._history.extend([*pending, reply])
                stop: TurnStopReason = (
                    "other" if response.stop_reason == "tool_use" else response.stop_reason
                )
                return self._result(reply.content, stop, turn_usage, turn_start)
            results: list[ToolResultMessage] = [
                execute_tool_call(call, self._tools) for call in reply.tool_calls
            ]
            self._history.extend([*pending, reply, *results])
            pending = []
        return self._result("", "max_steps", turn_usage, turn_start)

    def _result(
        self, text: str, stop_reason: TurnStopReason, usage: Usage, turn_start: int
    ) -> TurnResult:
        return TurnResult(text, stop_reason, usage, tuple(self._history[turn_start:]))
