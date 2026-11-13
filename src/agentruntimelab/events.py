"""Events: immutable facts about what happened during a run, kept in an append-only log"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from agentruntimelab.messages import (
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    TurnStopReason,
    UserMessage,
)


@dataclass(frozen=True)
class TurnStarted:
    message: UserMessage


@dataclass(frozen=True)
class ModelCallStarted:
    step: int


@dataclass(frozen=True)
class ModelCallFinished:
    step: int
    response: ModelResponse


@dataclass(frozen=True)
class ModelCallFailed:
    step: int
    error_type: str
    message: str
    status_code: int | None = None


@dataclass(frozen=True)
class ToolCallStarted:
    call: ToolCall


@dataclass(frozen=True)
class ToolCallFinished:
    result: ToolResultMessage


@dataclass(frozen=True)
class TurnFinished:
    stop_reason: TurnStopReason
    text: str


@dataclass(frozen=True)
class TurnFailed:
    error_type: str
    message: str


Event = (
    TurnStarted
    | ModelCallStarted
    | ModelCallFinished
    | ModelCallFailed
    | ToolCallStarted
    | ToolCallFinished
    | TurnFinished
    | TurnFailed
)

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class LoggedEvent:
    """An event as recoreded: its position in the log and when it was recorded"""

    seq: int
    timestamp: datetime
    event: Event


class EventLog:
    """An append-only, in-memory record of events, in the order they happened"""

    def __init__(self, clock: Clock = utc_now) -> None:
        self._clock = clock
        self._entries: list[LoggedEvent] = []

    def append(self, event: Event) -> LoggedEvent:
        entry = LoggedEvent(len(self._entries) + 1, timestamp=self._clock(), event=event)
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> tuple[LoggedEvent, ...]:
        return tuple(self._entries)

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(entry.event for entry in self._entries)
