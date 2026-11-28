"""Agent state: everything the agent knows, derived only from its events.

state = fold(events). The agent applies each event as it records it (live) and
folds a stored log to rebuild itself (restore): one function, so the two agree.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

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
    TurnStarted,
)
from agentruntimelab.memory import Memory
from agentruntimelab.messages import (
    Message,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)


@dataclass(frozen=True)
class AgentState:
    """What the agent knows at one point in its log."""

    config: SessionStarted | None = None
    history: tuple[Message, ...] = ()  # committed: what every later model call sees
    pending: tuple[Message, ...] = ()  # the open step's messages, not committed yet
    usage: Usage = Usage()
    summary: str | None = None  # stands in for history[:summarized] in what the model sees
    summarized: int = 0
    last_input_tokens: int = 0  # the last request's measured size; 0 after a compaction
    memories: tuple[Memory, ...] = ()  # loaded at the start, shown first in every request
    # The open turn: everything the loop needs to continue it, so that a new
    # process can pick it up after a crash. All reset when the turn ends.
    turn: UserMessage | None = None  # the message that started it
    turn_start: int = 0  # where its messages begin in history
    turn_usage: Usage = Usage()
    step: int = 0  # model calls finished in this turn; the next one is step + 1
    answer: ModelResponse | None = None  # the final response (no tool calls), once given
    calls_left: tuple[ToolCall, ...] = ()  # requested by the open step, without a result yet
    running: ToolCall | None = None  # started, not finished: unknown outcome after a crash

    @property
    def in_turn(self) -> bool:
        return self.turn is not None


def apply(state: AgentState, event: Event) -> AgentState:
    """The state after event. Raises ValueError if event can't happen in state."""
    _check(state, event)
    match event:
        case SessionStarted():
            return replace(state, config=event)
        case MemoryLoaded(memories=memories):
            return replace(state, memories=memories)
        case TurnStarted(message=message):
            return replace(state, turn=message, turn_start=len(state.history), pending=(message,))
        case ModelCallFinished(step=step, response=response):
            state = replace(
                state,
                step=step,
                usage=state.usage + response.usage,
                turn_usage=state.turn_usage + response.usage,
                last_input_tokens=response.usage.input_tokens,
            )
            reply = response.message
            if not reply.tool_calls:
                history = state.history + state.pending + (reply,)
                return replace(state, history=history, pending=(), answer=response)
            return replace(state, pending=state.pending + (reply,), calls_left=reply.tool_calls)
        case ToolCallStarted(call=call):
            return replace(state, running=call)
        case ToolCallFinished(result=result):
            return _with_result(state, result)
        case ToolCallDenied(call=call, reason=reason):
            denied = ToolResultMessage(
                call_id=call.id,
                name=call.name,
                content=f"Permission denied: {reason}",  # this wording is part of the log format
                is_error=True,
            )
            return _with_result(state, denied)
        case ContextCompacted(through=through, summary=summary, usage=usage):
            return replace(
                state,
                summary=summary,
                summarized=through,
                usage=state.usage + usage,
                turn_usage=state.turn_usage + usage,
                last_input_tokens=0,  # the next request will be measured afresh
            )
        case TurnFinished() | TurnFailed():
            return AgentState(
                config=state.config,
                history=state.history,
                usage=state.usage,
                summary=state.summary,
                summarized=state.summarized,
                last_input_tokens=state.last_input_tokens,
                memories=state.memories,
            )
    # TurnResumed, ModelCallStarted, ModelCallFailed, ToolCallApproved, CompactionStarted,
    # CompactionFailed: facts for the record. Until a model call finishes, it's as if it
    # never happened: it produced nothing. An approval lets the call start; only its
    # start and result change state. A summary changes state only once it exists.
    return state


def _with_result(state: AgentState, result: ToolResultMessage) -> AgentState:
    """The next call has its result: commit the step once every call has one."""
    pending = state.pending + (result,)
    calls_left = state.calls_left[1:]
    if not calls_left:
        history = state.history + pending
        return replace(state, history=history, pending=(), calls_left=(), running=None)
    return replace(state, pending=pending, calls_left=calls_left, running=None)


def fold(events: Iterable[Event]) -> AgentState:
    """The state after all events, starting from an empty agent."""
    state = AgentState()
    for event in events:
        state = apply(state, event)
    return state


def _check(state: AgentState, event: Event) -> None:
    name = type(event).__name__
    if state.config is None:
        if not isinstance(event, SessionStarted):
            raise ValueError(f"a log must start with SessionStarted, not {name}")
    elif isinstance(event, SessionStarted):
        raise ValueError("SessionStarted can only be the first event")
    elif isinstance(event, MemoryLoaded):
        if state.in_turn:
            raise ValueError("MemoryLoaded inside a turn")
        if state.memories:
            raise ValueError("MemoryLoaded a second time")
        if not event.memories:
            raise ValueError("MemoryLoaded with no memories")
    elif isinstance(event, TurnStarted):
        if state.in_turn:
            raise ValueError("TurnStarted while another turn is open")
    elif not state.in_turn:
        raise ValueError(f"{name} outside a turn")
    elif isinstance(event, CompactionStarted | ContextCompacted | CompactionFailed):
        _check_compaction(state, event)
    elif isinstance(event, ModelCallStarted | ModelCallFinished | ModelCallFailed):
        if state.calls_left:
            raise ValueError(f"{name} while tool calls are still to run")
        if state.answer is not None:
            raise ValueError(f"{name} after the turn's answer")
        if event.step != state.step + 1:
            raise ValueError(f"{name} for step {event.step}, but the next step is {state.step + 1}")
    elif isinstance(event, ToolCallStarted | ToolCallDenied | ToolCallApproved) and (
        state.running is not None or state.calls_left[:1] != (event.call,)
    ):
        raise ValueError(f"{name} for {event.call.id!r}, not the next call to run")
    elif isinstance(event, ToolCallFinished) and (
        state.running is None or event.result.call_id != state.running.id
    ):
        raise ValueError(f"ToolCallFinished for {event.result.call_id!r}, which isn't running")


def _check_compaction(
    state: AgentState, event: CompactionStarted | ContextCompacted | CompactionFailed
) -> None:
    name, through = type(event).__name__, event.through
    if state.calls_left:
        raise ValueError(f"{name} while tool calls are still to run")
    if state.answer is not None:
        raise ValueError(f"{name} after the turn's answer")
    if not state.summarized < through <= len(state.history):
        raise ValueError(
            f"{name} through {through}: must be past {state.summarized}, "
            f"within the {len(state.history)} messages of history"
        )
    if through < len(state.history) and isinstance(state.history[through], ToolResultMessage):
        raise ValueError(f"{name} through {through} would part a tool result from its call")
