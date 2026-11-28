"""The harness: the statful part that derives a stateless model"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agentruntimelab.context import (
    SUMMARY_SYSTEM,
    Compaction,
    View,
    compacted,
    everything,
    summary_request,
)
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
    CompactionFailed,
    CompactionStarted,
    ContextCompacted,
    Event,
    MemoryLoaded,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallApproved,
    ToolCallDenied,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnResumed,
    TurnStarted,
)
from agentruntimelab.memory import Memory
from agentruntimelab.messages import (
    Message,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    TurnStopReason,
    Usage,
    UserMessage,
)
from agentruntimelab.model import DEFAULT_RETRY, ModelError, ModelProvider, RetryPolicy
from agentruntimelab.permissions import Approver, Policy, allow_all
from agentruntimelab.state import AgentState, apply, fold
from agentruntimelab.tools import Tool, execute_tool_call


@dataclass(frozen=True)
class TurnResult:
    """Everything one send() produced."""

    text: str
    stop_reason: TurnStopReason
    usage: Usage
    messages: tuple[Message, ...]  # all messages sent and received in this turn


UNKNOWN_OUTCOME = (
    "The process stopped while this tool was running; it may or may not have taken effect."
)


class Agent:
    """Owns one conversation and runs the tool loop over a stateless model."""

    def __init__(
        self,
        model: ModelProvider,
        system_prompt: str | None = None,
        tools: Sequence[Tool] = (),
        max_steps: int = 10,
        log: EventLog | None = None,
        retry: RetryPolicy = DEFAULT_RETRY,
        sleep: Callable[[float], None] = time.sleep,
        policy: Policy = allow_all,
        approver: Approver | None = None,
        view: View = everything,
        compaction: Compaction | None = None,
        memories: Sequence[Memory] = (),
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
            if memories:  # a restored session keeps what its log says it was shown
                self._record(MemoryLoaded(tuple(memories)))
        elif self._state.config != config:
            raise ValueError(
                f"the log was recorded with {self._state.config}, but this agent has {config}"
            )
        self._retry = retry
        self._sleep = sleep
        self._policy = policy
        self._approver = approver
        self._view = view
        self._compaction = compaction

    @property
    def history(self) -> tuple[Message, ...]:
        """The conversation history."""
        return self._state.history

    @property
    def total_usage(self) -> Usage:
        """The total usage of the model."""
        return self._state.usage

    @property
    def unfinished_turn(self) -> UserMessage | None:
        """The message of a turn that was cut off (the process died); resume() continues it."""
        return self._state.turn

    @property
    def log(self) -> EventLog:
        """The record of everything that happen, including what history leaves out"""
        return self._log

    def send(self, text: str) -> TurnResult:
        """Run one turn and record it. An unfinished turn is abandoned first."""
        if self._state.in_turn:
            self._record(TurnFailed("Abandoned", "a new message was sent instead of resuming"))
        self._record(TurnStarted(UserMessage(content=text)))
        return self._run_turn()

    def resume(self) -> TurnResult:
        """Continue the unfinished turn from where its log stops. ValueError if there is none."""
        self._record(TurnResumed())  # refused outside a turn, before anything is written
        return self._run_turn()

    def _record(self, event: Event) -> None:
        """The only way the agent's state changes: validate, persist, then publish"""
        state = apply(self._state, event)
        self._log.append(event)
        self._state = state

    def _run_turn(self) -> TurnResult:
        """Run the open turn to its end and record how it ended: TurnFinished or TurnFailed."""
        try:
            result = self._continue_turn()
        except BaseException as exc:
            self._record(TurnFailed(error_type=type(exc).__name__, message=str(exc)))
            raise
        self._record(TurnFinished(stop_reason=result.stop_reason, text=result.text))
        return result

    def _continue_turn(self) -> TurnResult:
        """Do what the state says comes next, until the turn has a result.

        The next action depends only on the state, never on local variables, so a
        new process continues a turn exactly where the old one's log stops.
        """
        while True:
            state = self._state
            if state.running is not None:  # only after a crash
                self._finish_interrupted(state.running)
            elif state.calls_left:
                self._run_tool(state.calls_left[0])
            elif state.answer is not None:
                answer = state.answer
                stop: TurnStopReason = (
                    "other" if answer.stop_reason == "tool_use" else answer.stop_reason
                )
                return self._result(answer.message.content, stop)
            elif state.step >= self._max_steps:
                return self._result("", "max_steps")
            elif (through := self._compaction_due(state)) is not None:
                self._compact(through)
            else:
                shown = self._view(compacted(state))  # the record stays whole
                self._call_model(state.step + 1, shown)

    def _call_model(self, step: int, messages: list[Message]) -> None:
        """Call the model for this step, again after failures the policy says may pass."""
        response = self._attempts(
            ModelCallStarted(step=step),
            lambda: self._model.complete(self._system_prompt, messages, self._tool_spec),
            lambda exc: _failed(step, exc),
        )
        self._record(ModelCallFinished(step=step, response=response))

    def _compaction_due(self, state: AgentState) -> int | None:
        return None if self._compaction is None else self._compaction.due(state)

    def _compact(self, through: int) -> None:
        """Ask for a summary of history[:through] and record it: it stands in from now on."""
        request = summary_request(self._state, through)

        def summarise() -> ModelResponse:
            response = self._model.complete(SUMMARY_SYSTEM, request, ())
            if not response.message.content.strip():
                raise ModelError("the model wrote an empty summary", retryable=True)
            return response

        response = self._attempts(
            CompactionStarted(through), summarise, lambda exc: _compaction_failed(through, exc)
        )
        self._record(ContextCompacted(through, response.message.content, response.usage))

    def _attempts[R](
        self, start: Event, attempt: Callable[[], R], failed: Callable[[Exception], Event]
    ) -> R:
        """Record start, try; on failure record it, and again while the retry policy allows."""
        number = 1
        while True:
            self._record(start)
            try:
                return attempt()
            except Exception as exc:
                self._record(failed(exc))
                wait = self._retry.delay(exc, number) if isinstance(exc, ModelError) else None
                if wait is None:
                    raise
                self._sleep(wait)
                number += 1

    def _run_tool(self, call: ToolCall) -> None:
        """Run the call if the policy (or the person it asks) allows it; else deny it."""
        state = self._state
        decision = self._policy(call, state.history + state.pending)  # what the model has seen
        if decision.action == "deny":
            self._record(ToolCallDenied(call, decision.reason))
            return
        if decision.action == "ask":
            if self._approver is None:
                self._record(ToolCallDenied(call, f"{decision.reason} (nobody to ask)"))
                return
            if not self._approver(call, decision.reason):
                self._record(ToolCallDenied(call, f"{decision.reason} (denied by the user)"))
                return
            self._record(ToolCallApproved(call))
        self._record(ToolCallStarted(call))
        self._record(ToolCallFinished(execute_tool_call(call, self._tools)))

    def _finish_interrupted(self, call: ToolCall) -> None:
        """A call the dead process started but never finished: it may have taken effect.

        Run it again only if that is safe; otherwise tell the model the outcome is unknown.
        """
        tool = self._tools.get(call.name)
        if tool is not None and tool.idempotent:
            result = execute_tool_call(call, self._tools)
        else:
            result = ToolResultMessage(
                call_id=call.id, name=call.name, content=UNKNOWN_OUTCOME, is_error=True
            )
        self._record(ToolCallFinished(result))

    def _result(self, text: str, stop_reason: TurnStopReason) -> TurnResult:
        state = self._state
        return TurnResult(text, stop_reason, state.turn_usage, state.history[state.turn_start :])


def _compaction_failed(through: int, exc: Exception) -> CompactionFailed:
    """A failed summary call as plain data, like _failed."""
    if not isinstance(exc, ModelError):
        return CompactionFailed(through, type(exc).__name__, str(exc))
    return CompactionFailed(
        through, type(exc).__name__, str(exc), exc.status_code, exc.retryable, exc.retry_after
    )


def _failed(step: int, exc: Exception) -> ModelCallFailed:
    """A failed model call as plain data; a ModelError keeps its provider's facts."""
    if not isinstance(exc, ModelError):
        return ModelCallFailed(step, type(exc).__name__, str(exc))
    return ModelCallFailed(
        step, type(exc).__name__, str(exc), exc.status_code, exc.retryable, exc.retry_after
    )
