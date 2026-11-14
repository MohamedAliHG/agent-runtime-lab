"""The event log: an append-only record of events, in memory and optionally on disk."""

from collections.abc import Callable
from datetime import UTC, datetime

from agentruntimelab.events import Event, LoggedEvent

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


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
