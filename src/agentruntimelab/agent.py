"""The harness: the statful part that derives a stateless model"""

from collections.abc import Sequence
from dataclasses import dataclass

from agentruntimelab.events import (
    EventLog,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnStarted,
)
from agentruntimelab.messages import (
    Message,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    TurnStopReason,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelError, ModelProvider
from agentruntimelab.tools import Tool, execute_tool_call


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
        log: EventLog | None = None,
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
        self._log = log if log is not None else EventLog()

    @property
    def history(self) -> tuple[Message, ...]:
        """The conversation history."""
        return tuple(self._history)

    @property
    def total_usage(self) -> Usage:
        """The total usage of the model."""
        return self._total_usage

    @property
    def log(self) -> EventLog:
        """The record of everything that happen, including what history leaves out"""
        return self._log

    def send(self, text: str) -> TurnResult:
        """Run one turn and record it: TurnStarted, then TurnFinished or TurnFailed"""
        user = UserMessage(content=text)
        self._log.append(TurnStarted(user))
        try:
            result = self._run_turn(user=user)
        except BaseException as exc:
            self._log.append(TurnFailed(error=_describe(exc)))
            raise
        self._log.append(TurnFinished(stop_reason=result.stop_reason, text=result.text))
        return result

    def _run_turn(self, user: UserMessage) -> TurnResult:
        """Run the loop until the model answers without tools, or max_steps is hit.

        History is committed one step at a time. A failure on the first model call
        leaves the agent unchanged; a later failure keeps the completed steps,
        because their tool calls really happened.
        """
        turn_start = len(self._history)
        turn_usage = Usage()
        pending: list[Message] = [user]
        for step in range(1, self._max_steps + 1):
            response = self._call_model(step, [*self._history, *pending])
            turn_usage += response.usage
            self._total_usage += response.usage
            reply = response.message

            if not reply.tool_calls:
                self._history.extend([*pending, reply])
                stop: TurnStopReason = (
                    "other" if response.stop_reason == "tool_use" else response.stop_reason
                )
                return self._result(reply.content, stop, turn_usage, turn_start)
            results: list[ToolResultMessage] = [self._run_tool(call) for call in reply.tool_calls]
            self._history.extend([*pending, reply, *results])
            pending = []
        return self._result("", "max_steps", turn_usage, turn_start)

    def _call_model(self, step: int, messages: list[Message]) -> ModelResponse:
        self._log.append(ModelCallStarted(step=step))
        try:
            response = self._model.complete(self._system_prompt, messages, self._tool_spec)
        except Exception as exc:
            status = exc.status_code if isinstance(exc, ModelError) else None
            self._log.append(ModelCallFailed(step=step, error=_describe(exc), status_code=status))
            raise
        self._log.append(ModelCallFinished(step=step, response=response))
        return response

    def _run_tool(self, call: ToolCall) -> ToolResultMessage:
        self._log.append(ToolCallStarted(call))
        result = execute_tool_call(call, self._tools)
        self._log.append(ToolCallFinished(result))
        return result

    def _result(
        self, text: str, stop_reason: TurnStopReason, usage: Usage, turn_start: int
    ) -> TurnResult:
        return TurnResult(text, stop_reason, usage, tuple(self._history[turn_start:]))


def _describe(exc: BaseException) -> str:
    """'ModelError: down', or just 'KeyboardInterrupt' when there is no message."""
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__
