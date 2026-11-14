"""EventLog.open contract: the log survives the process.

- Every append is on disk (flushed and fsynced) before it returns.
- Reopening a file gives back exactly the entries written, and seq continues.
- A line counts only once its newline is on disk: a torn last line (the process
  died mid-write) is dropped and cut off the file, so appends start clean.
- Anything else wrong in the file is corruption, not a crash: refuse to load,
  and don't modify the file.
- One writer at a time: while a log is open, opening the same file again is
  refused before anything is read or cut. The lock dies with the process.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentruntimelab import event_log
from agentruntimelab.agent import Agent
from agentruntimelab.codec import decode_entry, encode_entry
from agentruntimelab.event_log import EventLog, LogLockedError
from agentruntimelab.events import (
    LoggedEvent,
    ModelCallStarted,
    TurnFinished,
    TurnStarted,
)
from agentruntimelab.messages import AssistantMessage, ModelResponse, Usage, UserMessage
from agentruntimelab.model import ScriptedModel

T0 = datetime(2026, 11, 14, 10, 0, 0, tzinfo=UTC)


def ticking_clock() -> event_log.Clock:
    times = iter(T0 + timedelta(seconds=i) for i in range(1000))
    return lambda: next(times)


def write_events(path: Path, count: int) -> tuple[LoggedEvent, ...]:
    with EventLog.open(path, clock=ticking_clock()) as log:
        for step in range(1, count + 1):
            log.append(ModelCallStarted(step=step))
        return log.entries


# --- writing ------------------------------------------------------------------------


def test_open_on_a_missing_file_starts_empty_and_creates_it(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"

    with EventLog.open(path) as log:
        assert log.entries == ()

    assert path.exists()


def test_each_append_is_one_decodable_line_in_the_file(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"

    entries = write_events(path, 3)

    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[-1] == ""  # the file ends with a newline: the last entry is committed
    assert tuple(decode_entry(line) for line in lines[:-1]) == entries


def test_an_append_is_in_the_file_before_append_returns(tmp_path: Path) -> None:
    """No close() needed: a crash right after append must not lose the entry."""
    path = tmp_path / "session.jsonl"
    log = EventLog.open(path)

    entry = log.append(ModelCallStarted(step=1))

    assert path.read_text(encoding="utf-8") == encode_entry(entry) + "\n"
    log.close()


def test_every_append_is_fsynced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """flush() reaches the OS (survives kill -9); fsync() reaches the disk (power loss)."""
    synced: list[int] = []
    monkeypatch.setattr(os, "fsync", synced.append)

    write_events(tmp_path / "session.jsonl", 3)

    assert len(synced) == 3


def test_failed_write_is_not_added_to_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Durable first, then visible: memory never claims what the disk may not have."""

    def broken_fsync(fd: int) -> None:
        raise OSError("disk on fire")

    log = EventLog.open(tmp_path / "session.jsonl")
    monkeypatch.setattr(os, "fsync", broken_fsync)

    with pytest.raises(OSError):
        log.append(ModelCallStarted(step=1))

    assert log.entries == ()
    log.close()


def test_in_memory_log_writes_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    EventLog().append(ModelCallStarted(step=1))

    assert list(tmp_path.iterdir()) == []


# --- reopening ----------------------------------------------------------------------


def test_reopening_gives_back_exactly_what_was_written(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    written = write_events(path, 3)

    with EventLog.open(path) as log:
        assert log.entries == written


def test_appends_after_reopening_continue_the_sequence(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_events(path, 2)

    with EventLog.open(path) as log:
        assert log.append(ModelCallStarted(step=3)).seq == 3

    with EventLog.open(path) as log:
        assert [e.seq for e in log.entries] == [1, 2, 3]


def test_text_with_unicode_line_separators_survives(tmp_path: Path) -> None:
    """U+2028 is a line break to str.splitlines(), but not to JSON lines."""
    path = tmp_path / "session.jsonl"
    tricky = TurnStarted(UserMessage("a b c\x85d × é"))

    with EventLog.open(path) as log:
        log.append(tricky)

    with EventLog.open(path) as log:
        assert log.events == (tricky,)


def test_an_agent_run_survives_in_the_file(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    hi = ModelResponse(AssistantMessage("hi"), Usage(3, 1), "end_turn")

    with EventLog.open(path) as log:
        Agent(ScriptedModel([hi]), log=log).send("hello")
        recorded = log.entries

    with EventLog.open(path) as reopened:
        assert reopened.entries == recorded
        assert reopened.events[-1] == TurnFinished(stop_reason="end_turn", text="hi")


# --- crash recovery: a torn last line -----------------------------------------------


@pytest.mark.parametrize(
    "tail",
    [
        b'{"v": 1, "seq": 3, "timest',  # cut mid-line
        b"",  # (control: nothing torn)
        None,  # complete JSON whose newline never reached the disk
    ],
    ids=["cut-mid-line", "nothing-torn", "complete-json-without-newline"],
)
def test_torn_last_line_is_dropped_and_cut_off(tmp_path: Path, tail: bytes | None) -> None:
    path = tmp_path / "session.jsonl"
    written = write_events(path, 2)
    complete = path.read_bytes()
    if tail is None:
        tail = encode_entry(LoggedEvent(3, T0, ModelCallStarted(step=3))).encode("utf-8")
    path.write_bytes(complete + tail)

    with EventLog.open(path) as log:
        assert log.entries == written
        assert path.read_bytes() == complete  # the fragment is gone from the file...
        log.append(ModelCallStarted(step=3))

    with EventLog.open(path) as log:  # ...so the next append starts on a clean line
        assert [e.seq for e in log.entries] == [1, 2, 3]


# --- corruption: refuse, and leave the file alone -----------------------------------


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda lines: [lines[0], b"garbage", lines[1]],  # a bad line in the middle
        lambda lines: [lines[1], lines[0]],  # out of order
        lambda lines: [lines[0], lines[0]],  # duplicated seq
        lambda lines: [lines[1]],  # a gap: seq 1 missing
        lambda lines: [lines[0], b"\xff\xfe not utf-8"],  # undecodable bytes
    ],
    ids=["bad-middle-line", "out-of-order", "duplicate-seq", "seq-gap", "not-utf8"],
)
def test_corrupt_file_is_refused_and_left_untouched(
    tmp_path: Path, corrupt: Callable[[list[bytes]], list[bytes]]
) -> None:
    path = tmp_path / "session.jsonl"
    write_events(path, 2)
    lines = path.read_bytes().split(b"\n")[:-1]
    damaged = b"\n".join(corrupt(lines)) + b"\n" + b'{"torn'
    path.write_bytes(damaged)

    with pytest.raises(ValueError):
        EventLog.open(path)

    assert path.read_bytes() == damaged  # not even the torn tail was cut


# --- one writer at a time -----------------------------------------------------------

# A separate process that opens the log, appends, says so, then waits to be killed.
WRITER = """
import sys, time
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import ModelCallStarted

log = EventLog.open(sys.argv[1])
log.append(ModelCallStarted(step=1))
print("locked", flush=True)
time.sleep(60)
"""


def test_a_second_open_of_the_same_file_is_refused(tmp_path: Path) -> None:
    """Two writers would both append seq n+1 and leave a file that can't be loaded."""
    path = tmp_path / "session.jsonl"

    with EventLog.open(path), pytest.raises(LogLockedError):
        EventLog.open(path)


def test_closing_releases_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    EventLog.open(path).close()

    with EventLog.open(path) as log:
        assert log.entries == ()


def test_a_refused_open_does_not_cut_the_writers_line_in_progress(tmp_path: Path) -> None:
    """A line without its newline yet may be a live write, not a crash fragment.

    Recovery may only cut it while no one else is writing: lock first, then load.
    """
    path = tmp_path / "session.jsonl"
    with EventLog.open(path) as writer:
        writer.append(ModelCallStarted(step=1))
        with path.open("ab") as file:
            file.write(b'{"v": 1, "seq": 2, "timest')  # the writer is halfway through a line
        in_progress = path.read_bytes()

        with pytest.raises(LogLockedError):
            EventLog.open(path)

        assert path.read_bytes() == in_progress


def test_a_refused_corrupt_file_is_not_left_locked(tmp_path: Path) -> None:
    """A failed open must release the lock, even while the caller still holds the error."""
    path = tmp_path / "session.jsonl"
    path.write_bytes(b"garbage\n")

    with pytest.raises(ValueError) as refused:  # kept alive: its traceback holds open's frame
        EventLog.open(path)

    path.write_bytes(b"")  # repaired
    with EventLog.open(path) as log:
        assert log.entries == ()
    assert refused.type is ValueError


def test_a_killed_writer_does_not_leave_the_file_locked(tmp_path: Path) -> None:
    """The kernel drops the lock with the process: no stale lock after kill -9."""
    path = tmp_path / "session.jsonl"
    child = subprocess.Popen(
        [sys.executable, "-c", WRITER, str(path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "locked\n"
        with pytest.raises(LogLockedError):  # the child really holds it...
            EventLog.open(path)
    finally:
        child.kill()  # SIGKILL: no close(), no cleanup, no finally in the child
        child.wait(timeout=10)
        if child.stdout is not None:
            child.stdout.close()

    with EventLog.open(path) as log:  # ...and the kill released it
        assert log.events == (ModelCallStarted(step=1),)
