"""The harness: the statful part that derives a stateless model"""

from collections.abc import Sequence
from dataclasses import dataclass

from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
    Event,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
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
    TurnStopReason,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelError, ModelProvider
from agentruntimelab.state import apply, fold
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
        self._log = log if log is not None else EventLog()
        self._state = fold(self._log.events)  # empty log: AgentState(); raises if nonsense
        config = SessionStarted(system_prompt, tuple(self._tools), max_steps)
        if self._state.config is None:
            self._record(config)
        elif self._state.config != config:
            raise ValueError(
                f"the log was recorded with {self._state.config}, but this agent has {config}"
            )
        if self._state.in_turn:
            self._record(TurnFailed("Abandoned", "the process ended before the turn finished"))

    @property
    def history(self) -> tuple[Message, ...]:
        """The conversation history."""
        return self._state.history

    @property
    def total_usage(self) -> Usage:
        """The total usage of the model."""
        return self._state.usage

    @property
    def log(self) -> EventLog:
        """The record of everything that happen, including what history leaves out"""
        return self._log

    def send(self, text: str) -> TurnResult:
        """Run one turn and record it: TurnStarted, then TurnFinished or TurnFailed"""
        self._record(TurnStarted(UserMessage(content=text)))
        try:
            result = self._run_turn()
        except BaseException as exc:
            self._record(TurnFailed(error_type=type(exc).__name__, message=str(exc)))
            raise
        self._record(TurnFinished(stop_reason=result.stop_reason, text=result.text))
        return result

    def _record(self, event: Event) -> None:
        """The only way the agent's state changes: validate, persist, then publish"""
        state = apply(self._state, event)
        self._log.append(event)
        self._state = state

    def _run_turn(self) -> TurnResult:
        """Run the loop until the model answers without tools, or max_steps is hit.

        History is committed one step at a time. A failure on the first model call
        leaves the agent unchanged; a later failure keeps the completed steps,
        because their tool calls really happened.
        """
        turn_start = len(self._state.history)
        turn_usage = Usage()
        for step in range(1, self._max_steps + 1):
            response = self._call_model(step, [*self._state.history, *self._state.pending])
            turn_usage += response.usage
            reply = response.message

            if not reply.tool_calls:
                stop: TurnStopReason = (
                    "other" if response.stop_reason == "tool_use" else response.stop_reason
                )
                return self._result(reply.content, stop, turn_usage, turn_start)
            for call in reply.tool_calls:
                self._run_tool(call)
        return self._result("", "max_steps", turn_usage, turn_start)

    def _call_model(self, step: int, messages: list[Message]) -> ModelResponse:
        self._record(ModelCallStarted(step=step))
        try:
            response = self._model.complete(self._system_prompt, messages, self._tool_spec)
        except Exception as exc:
            status = exc.status_code if isinstance(exc, ModelError) else None
            failed = ModelCallFailed(
                step=step, error_type=type(exc).__name__, message=str(exc), status_code=status
            )
            self._record(failed)
            raise
        self._record(ModelCallFinished(step=step, response=response))
        return response

    def _run_tool(self, call: ToolCall) -> None:
        self._record(ToolCallStarted(call))
        self._record(ToolCallFinished(execute_tool_call(call, self._tools)))

    def _result(
        self, text: str, stop_reason: TurnStopReason, usage: Usage, turn_start: int
    ) -> TurnResult:
        return TurnResult(text, stop_reason, usage, self._state.history[turn_start:])
