"""Agent state: everything the agent knows, derived only from its events.

state = fold(events). The agent applies each event as it records it (live) and
folds a stored log to rebuild itself (restore): one function, so the two agree.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from agentruntimelab.events import (
    Event,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnStarted,
)
from agentruntimelab.messages import Message, ToolCall, Usage


@dataclass(frozen=True)
class AgentState:
    """What the agent knows at one point in its log."""

    config: SessionStarted | None = None
    history: tuple[Message, ...] = ()  # committed: what every later model call sees
    pending: tuple[Message, ...] = ()  # the open step's messages, not committed yet
    usage: Usage = Usage()
    in_turn: bool = False
    # Where the open turn is, so that a turn cut off by a crash can be continued:
    step: int = 0  # the last model call started in this turn
    calls_left: tuple[ToolCall, ...] = ()  # requested by the open step, without a result yet
    running: ToolCall | None = None  # started, not finished: unknown outcome after a crash


def apply(state: AgentState, event: Event) -> AgentState:
    """The state after event. Raises ValueError if event can't happen in state."""
    _check(state, event)
    match event:
        case SessionStarted():
            return replace(state, config=event)
        case TurnStarted(message=message):
            return replace(state, in_turn=True, pending=(message,))
        case ModelCallStarted(step=step):
            return replace(state, step=step)
        case ModelCallFinished(response=response):
            usage = state.usage + response.usage
            reply = response.message
            if not reply.tool_calls:
                history = state.history + state.pending + (reply,)
                return replace(state, usage=usage, history=history, pending=())
            pending = state.pending + (reply,)
            return replace(state, usage=usage, pending=pending, calls_left=reply.tool_calls)
        case ToolCallStarted(call=call):
            return replace(state, running=call)
        case ToolCallFinished(result=result):
            pending = state.pending + (result,)
            calls_left = state.calls_left[1:]
            if not calls_left:
                history = state.history + pending
                return replace(state, history=history, pending=(), calls_left=(), running=None)
            return replace(state, pending=pending, calls_left=calls_left, running=None)
        case TurnFinished() | TurnFailed():
            return AgentState(config=state.config, history=state.history, usage=state.usage)
    return state  # ModelCallFailed: a fact about one attempt, for the record only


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
    elif isinstance(event, TurnStarted):
        if state.in_turn:
            raise ValueError("TurnStarted while another turn is open")
    elif not state.in_turn:
        raise ValueError(f"{name} outside a turn")
    elif isinstance(event, ModelCallStarted) and state.calls_left:
        raise ValueError("ModelCallStarted while tool calls are still to run")
    elif isinstance(event, ToolCallStarted) and (
        state.running is not None or state.calls_left[:1] != (event.call,)
    ):
        raise ValueError(f"ToolCallStarted for {event.call.id!r}, not the next call to run")
    elif isinstance(event, ToolCallFinished) and (
        state.running is None or event.result.call_id != state.running.id
    ):
        raise ValueError(f"ToolCallFinished for {event.result.call_id!r}, which isn't running")
