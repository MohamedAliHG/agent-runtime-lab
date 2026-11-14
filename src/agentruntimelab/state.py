"""Agent state: everything the agent knows, derived only from its events.
state = fold(events). The agent applies each event as it records it (live) and
folds a stored log to rebuild itself (restore): one function, so the two agree
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from agentruntimelab.events import (
    Event,
    ModelCallFinished,
    SessionStarted,
    ToolCallFinished,
    TurnFailed,
    TurnFinished,
    TurnStarted,
)
from agentruntimelab.messages import Message, Usage


@dataclass(frozen=True)
class AgentState:
    """What the agent knows at one point in its log"""

    config: SessionStarted | None = None
    history: tuple[Message, ...] = ()  # committed: what every later model call sees
    pending: tuple[Message, ...] = ()  # the open step's messages, not committed yet
    usage: Usage = Usage()
    in_turn: bool = False
    awaiting: int = 0  # tool results still missing before the open step completes


def apply(state: AgentState, event: Event) -> AgentState:
    """The state after event. Raises ValueError if event can't happen in state"""
    _check(state, event)
    match event:
        case SessionStarted():
            return replace(state, config=event)
        case TurnStarted(message=message):
            return replace(state, in_turn=True, pending=(message,))
        case ModelCallFinished(response=response):
            usage = state.usage + response.usage
            reply = response.message
            if not reply.tool_calls:
                history = state.history + state.pending + (reply,)
                return replace(state, usage=usage, history=history, pending=())
            pending = state.pending + (reply,)
            return replace(state, usage=usage, pending=pending, awaiting=len(reply.tool_calls))
        case ToolCallFinished(result=result):
            pending = state.pending + (result,)
            if state.awaiting == 1:
                return replace(state, history=state.history + pending, pending=(), awaiting=0)
            return replace(state, pending=pending, awaiting=state.awaiting - 1)
        case TurnFinished() | TurnFailed():
            return replace(state, in_turn=False, pending=(), awaiting=0)
    return state


def fold(events: Iterable[Event]) -> AgentState:
    """The state after all events, starting from an empty agent"""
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
    elif isinstance(event, ToolCallFinished) and state.awaiting == 0:
        raise ValueError("ToolCallFinished without a tool call waiting for it")
