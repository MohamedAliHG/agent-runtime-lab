"""EventLog contract: an append-only, ordered record of immutable facts.

The log, not the event, owns *when* and *in what order*: events are pure facts
(comparable with ==), and the log wraps each one in a LoggedEvent with a
sequence number and a timestamp from an injectable clock.
"""

import dataclasses
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
    Event,
    LoggedEvent,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnResumed,
    TurnStarted,
)
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def fake_clock(
    start: datetime = T0, tick: timedelta = timedelta(seconds=1)
) -> Callable[[], datetime]:
    """A deterministic clock: each call returns the previous time plus one tick."""
    times = iter(start + i * tick for i in range(1_000_000))
    return lambda: next(times)


HEY = ModelResponse(AssistantMessage("hey"), Usage(3, 1), "end_turn")

ALL_EVENTS: list[Event] = [
    SessionStarted(system_prompt="Be brief.", tool_names=("multiply",), max_steps=10),
    TurnStarted(UserMessage("hi")),
    TurnResumed(),
    ModelCallStarted(step=1),
    ModelCallFinished(step=1, response=HEY),
    ModelCallFailed(step=1, error_type="ModelError", message="down", status_code=503),
    ToolCallStarted(ToolCall(id="c1", name="multiply", arguments={"a": 2, "b": 3})),
    ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="6")),
    TurnFinished(stop_reason="end_turn", text="hey"),
    TurnFailed(error_type="ModelError", message="down"),
]


def test_new_log_is_empty() -> None:
    assert EventLog().entries == ()
    assert EventLog().events == ()


def test_append_assigns_contiguous_sequence_numbers_starting_at_one() -> None:
    log = EventLog()

    for event in ALL_EVENTS:
        log.append(event)

    assert [entry.seq for entry in log.entries] == list(range(1, len(ALL_EVENTS) + 1))


def test_events_come_back_in_append_order_and_unchanged() -> None:
    log = EventLog()

    for event in ALL_EVENTS:
        log.append(event)

    assert log.events == tuple(ALL_EVENTS)


def test_append_returns_the_logged_entry() -> None:
    log = EventLog(clock=fake_clock())

    entry = log.append(ModelCallStarted(step=1))

    assert entry == LoggedEvent(seq=1, timestamp=T0, event=ModelCallStarted(step=1))
    assert log.entries == (entry,)


def test_timestamps_come_from_the_injected_clock() -> None:
    log = EventLog(clock=fake_clock())

    log.append(ModelCallStarted(step=1))
    log.append(ModelCallStarted(step=2))

    assert [entry.timestamp for entry in log.entries] == [T0, T0 + timedelta(seconds=1)]


def test_default_clock_gives_timezone_aware_utc_time() -> None:
    """Naive datetimes are ambiguous ("12:00 where?"); a record must not be."""
    before = datetime.now(UTC)
    entry = EventLog().append(ModelCallStarted(step=1))
    after = datetime.now(UTC)

    assert entry.timestamp.tzinfo is not None
    assert entry.timestamp.utcoffset() == timedelta(0)
    assert before <= entry.timestamp <= after


def test_entries_and_events_are_snapshots_callers_cannot_mutate() -> None:
    log = EventLog()
    log.append(ModelCallStarted(step=1))

    snapshot = log.entries
    with pytest.raises(AttributeError):
        snapshot.append(snapshot[0])  # type: ignore[attr-defined]

    log.append(ModelCallStarted(step=2))
    assert len(snapshot) == 1
    assert len(log.entries) == 2


@pytest.mark.parametrize("event", ALL_EVENTS)
def test_events_are_immutable(event: object) -> None:
    fields = dataclasses.fields(event)  # type: ignore[arg-type]
    field_name = fields[0].name if fields else "added_later"  # TurnResumed has no fields
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(event, field_name, "changed")


def test_logged_entries_are_immutable() -> None:
    entry = EventLog().append(ModelCallStarted(step=1))

    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.seq = 99  # type: ignore[misc]


def test_separate_logs_do_not_share_entries() -> None:
    a, b = EventLog(), EventLog()

    a.append(ModelCallStarted(step=1))

    assert b.entries == ()
    assert a.append(ModelCallStarted(step=2)).seq == 2
    assert b.append(ModelCallStarted(step=1)).seq == 1
