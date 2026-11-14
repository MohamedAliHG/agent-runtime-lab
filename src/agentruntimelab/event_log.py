"""The event log: an append-only record of events, in memory and optionally on disk."""

import fcntl
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Self

from agentruntimelab.codec import decode_entry, encode_entry
from agentruntimelab.events import Event, LoggedEvent

Clock = Callable[[], datetime]


class LogLockedError(Exception):
    """The log file is already open for writing, by this process or another."""


def utc_now() -> datetime:
    return datetime.now(UTC)


class EventLog:
    """An append-only, in-memory record of events, in the order they happened.

    EventLog() keeps entries in memory only. EventLog.open(path) also writes each
    entry as one line of a JSON-lines file, on disk before append returns."""

    def __init__(self, clock: Clock = utc_now) -> None:
        self._clock = clock
        self._entries: list[LoggedEvent] = []
        self._file: BinaryIO | None = None

    @classmethod
    def open(cls, path: str | Path, clock: Clock = utc_now) -> Self:
        """Lock the file (creating it if needed), load its entries, then append to it.

        Raises LogLockedError if the file is already open for writing. The lock
        is released by close(), or by the kernel if the process dies.
        """
        path = Path(path)
        file = path.open("ab")
        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            file.close()
            raise LogLockedError(f"{path} is already open by another writer") from None
        try:
            entries = _load(path)
        except BaseException:
            file.close()
            raise
        log = cls(clock)
        log._entries = entries
        log._file = file
        return log

    def append(self, event: Event) -> LoggedEvent:
        entry = LoggedEvent(seq=len(self._entries) + 1, timestamp=self._clock(), event=event)
        if self._file is not None:
            self._file.write((encode_entry(entry) + "\n").encode("utf-8"))
            self._file.flush()
            os.fsync(self._file.fileno())
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> tuple[LoggedEvent, ...]:
        return tuple(self._entries)

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(entry.event for entry in self._entries)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _load(path: Path) -> list[LoggedEvent]:
    """Every committed entry in the file. A line is committed once its newline is on disk.

    Raises ValueError, without touching the file, if a committed line is invalid or
    out of sequence. Otherwise cuts off a torn last line left by a crash mid-write.
    """
    raw = path.read_bytes()
    committed = raw.rfind(b"\n") + 1
    entries: list[LoggedEvent] = []
    for number, line in enumerate(raw[:committed].split(b"\n")[:-1], start=1):
        try:
            entry = decode_entry(line.decode("utf-8"))
        except ValueError as exc:
            raise ValueError(f"{path}, line {number}: {exc}") from exc
        if entry.seq != number:
            raise ValueError(f"{path}, line {number}: expected seq {number}, got {entry.seq}")
        entries.append(entry)
    if committed < len(raw):
        with path.open("r+b") as file:
            file.truncate(committed)
    return entries
