"""Codec contract: a LoggedEvent becomes one JSON line, and comes back unchanged.

Two kinds of test guard a persisted format, and neither is enough alone:
- round-trip tests: encode then decode gives the original. They catch lossy
  encoding (tuples coming back as lists, timezones dropped), but NOT schema
  changes, because both sides change together.
- golden tests: a fixed line written by version 1 still decodes. They catch
  schema changes (a renamed field or class) that would make old files unreadable.
"""

import json
from datetime import UTC, datetime

import pytest

from agentruntimelab.codec import decode_entry, encode_entry
from agentruntimelab.events import (
    CompactionFailed,
    CompactionStarted,
    ContextCompacted,
    Event,
    LoggedEvent,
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
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)

T = datetime(2026, 11, 14, 9, 30, 15, 123456, tzinfo=UTC)
CALL = ToolCall(id="c1", name="multiply", arguments={"a": 2, "b": 3.5, "nested": {"k": [1, 2]}})

EVERY_KIND: list[Event] = [
    SessionStarted(system_prompt="Be brief.", tool_names=("multiply", "read"), max_steps=10),
    SessionStarted(system_prompt=None, tool_names=(), max_steps=1),
    MemoryLoaded((Memory("m1", "The alias is oncall-blue."), Memory("m3", "Été"))),
    TurnStarted(UserMessage("What's 2 × 3.5?\nThanks")),
    TurnResumed(),
    ModelCallStarted(step=1),
    ModelCallFinished(
        step=1,
        response=ModelResponse(AssistantMessage("", tool_calls=(CALL,)), Usage(80, 12), "tool_use"),
    ),
    ModelCallFinished(
        step=2,
        response=ModelResponse(AssistantMessage("It's 7."), Usage(95, 4), "end_turn"),
    ),
    ModelCallFailed(step=2, error_type="ModelError", message="down", status_code=503),
    ModelCallFailed(step=1, error_type="RuntimeError", message="bug", status_code=None),
    ModelCallFailed(
        step=1,
        error_type="ModelError",
        message="rate limited",
        status_code=429,
        retryable=True,
        retry_after=2.5,
    ),
    ToolCallStarted(CALL),
    ToolCallDenied(CALL, "multiplying is not allowed today"),
    ToolCallApproved(CALL),
    CompactionStarted(through=4),
    CompactionFailed(4, "ModelError", "empty summary", None, True, None),
    ContextCompacted(through=4, summary="Day 1: fine.\nLeft: day 2.", usage=Usage(120, 40)),
    ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="7.0")),
    ToolCallFinished(
        ToolResultMessage(call_id="c2", name="read", content="FileNotFoundError: x", is_error=True)
    ),
    TurnFinished(stop_reason="max_steps", text=""),
    TurnFailed(error_type="KeyboardInterrupt", message=""),
]


def entry(event: Event, seq: int = 1) -> LoggedEvent:
    return LoggedEvent(seq=seq, timestamp=T, event=event)


# --- round trip: nothing is lost ----------------------------------------------------


@pytest.mark.parametrize("event", EVERY_KIND, ids=lambda e: type(e).__name__)
def test_every_event_kind_round_trips_unchanged(event: Event) -> None:
    original = entry(event, seq=42)

    assert decode_entry(encode_entry(original)) == original


def test_tool_calls_come_back_as_a_tuple_not_a_list() -> None:
    """JSON has no tuples. (call,) == [call] is False, so a list would break equality."""
    response = ModelResponse(AssistantMessage(tool_calls=(CALL,)), Usage(1, 1), "tool_use")
    decoded = decode_entry(encode_entry(entry(ModelCallFinished(step=1, response=response)))).event

    assert isinstance(decoded, ModelCallFinished)
    assert isinstance(decoded.response.message.tool_calls, tuple)


def test_tool_names_come_back_as_a_tuple_not_a_list() -> None:
    """A restored config is compared with ==; ("a",) == ["a"] is False."""
    started = SessionStarted(system_prompt=None, tool_names=("multiply",), max_steps=3)
    decoded = decode_entry(encode_entry(entry(started))).event

    assert isinstance(decoded, SessionStarted)
    assert isinstance(decoded.tool_names, tuple)


def test_timestamp_comes_back_timezone_aware_with_microseconds() -> None:
    decoded = decode_entry(encode_entry(entry(ModelCallStarted(step=1))))

    assert decoded.timestamp == T
    assert decoded.timestamp.utcoffset() is not None


# --- the line format ----------------------------------------------------------------


def test_an_entry_is_exactly_one_line_even_when_text_contains_newlines() -> None:
    """One event per line is what makes a torn write detectable and appends cheap."""
    line = encode_entry(entry(TurnStarted(UserMessage("line one\nline two\r\nthree"))))

    assert "\n" not in line
    assert "\r" not in line


def test_line_is_a_versioned_json_object_with_envelope_and_data() -> None:
    line = encode_entry(entry(ModelCallStarted(step=3), seq=7))

    assert json.loads(line) == {
        "v": 1,
        "seq": 7,
        "timestamp": "2026-11-14T09:30:15.123456+00:00",
        "type": "ModelCallStarted",
        "data": {"step": 3},
    }


def test_non_ascii_text_stays_readable_in_the_file() -> None:
    line = encode_entry(entry(TurnStarted(UserMessage("2 × 3 = 6, café"))))

    assert "2 × 3 = 6, café" in line


# --- golden lines: files written by version 1 must stay readable --------------------

GOLDEN_V1 = [
    (
        '{"v": 1, "seq": 1, "timestamp": "2026-11-14T09:30:15.123456+00:00", '
        '"type": "TurnStarted", "data": {"message": {"content": "2x3?"}}}',
        TurnStarted(UserMessage("2x3?")),
    ),
    (
        '{"v": 1, "seq": 1, "timestamp": "2026-11-14T09:30:15.123456+00:00", '
        '"type": "ModelCallFinished", "data": {"step": 1, "response": {"message": '
        '{"content": "", "tool_calls": [{"id": "c1", "name": "multiply", '
        '"arguments": {"a": 2, "b": 3}}]}, "usage": {"input_tokens": 80, '
        '"output_tokens": 12}, "stop_reason": "tool_use"}}}',
        ModelCallFinished(
            step=1,
            response=ModelResponse(
                AssistantMessage(
                    tool_calls=(ToolCall(id="c1", name="multiply", arguments={"a": 2, "b": 3}),)
                ),
                Usage(80, 12),
                "tool_use",
            ),
        ),
    ),
    (
        '{"v": 1, "seq": 1, "timestamp": "2026-11-14T09:30:15.123456+00:00", '
        '"type": "ToolCallFinished", "data": {"result": {"call_id": "c1", '
        '"content": "6", "name": "multiply", "is_error": false}}}',
        ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="6")),
    ),
    (  # written before retries: retryable and retry_after take their defaults
        '{"v": 1, "seq": 1, "timestamp": "2026-11-14T09:30:15.123456+00:00", '
        '"type": "ModelCallFailed", "data": {"step": 2, "error_type": "ModelError", '
        '"message": "down", "status_code": 503}}',
        ModelCallFailed(step=2, error_type="ModelError", message="down", status_code=503),
    ),
    (  # added after v1 shipped: a new kind is additive, so old lines above still decode
        '{"v": 1, "seq": 1, "timestamp": "2026-11-14T09:30:15.123456+00:00", '
        '"type": "SessionStarted", "data": {"system_prompt": "Be brief.", '
        '"tool_names": ["multiply"], "max_steps": 10}}',
        SessionStarted(system_prompt="Be brief.", tool_names=("multiply",), max_steps=10),
    ),
    (
        '{"v": 1, "seq": 1, "timestamp": "2026-11-14T09:30:15.123456+00:00", '
        '"type": "TurnResumed", "data": {}}',
        TurnResumed(),
    ),
]


@pytest.mark.parametrize(("line", "expected"), GOLDEN_V1, ids=lambda x: "")
def test_version_1_lines_still_decode(line: str, expected: Event) -> None:
    assert decode_entry(line) == entry(expected)


# --- malformed input is refused with one exception type -----------------------------

GOOD = encode_entry(entry(ModelCallStarted(step=1)))
SESSION = encode_entry(entry(SessionStarted(system_prompt=None, tool_names=("a",), max_steps=2)))


@pytest.mark.parametrize(
    "line",
    [
        "",  # empty line
        "not json",
        GOOD[: len(GOOD) // 2],  # a torn write: the process died mid-line
        "[1, 2, 3]",  # JSON, but not an object
        GOOD.replace('"v": 1', '"v": 2'),  # written by a future version
        GOOD.replace('"type": "ModelCallStarted"', '"type": "Teleported"'),  # unknown kind
        GOOD.replace('{"step": 1}', "{}"),  # missing field
        GOOD.replace('{"step": 1}', '{"step": 1, "extra": true}'),  # unexpected field
        GOOD.replace('"seq": 1, ', ""),  # missing envelope field
        GOOD.replace("2026-11-14T09:30:15.123456+00:00", "yesterday"),  # bad timestamp
        SESSION.replace('"max_steps": 2', '"max_steps": 2, "model": "x"'),  # unexpected field
        SESSION.replace('"tool_names": ["a"], ', ""),  # missing field
        encode_entry(entry(TurnResumed())).replace("{}", '{"by": "pid 42"}'),  # unexpected field
    ],
    ids=[
        "empty",
        "not-json",
        "torn",
        "not-object",
        "future-version",
        "unknown-type",
        "missing-field",
        "extra-field",
        "missing-seq",
        "bad-timestamp",
        "session-extra-field",
        "session-missing-field",
        "resumed-extra-field",
    ],
)
def test_malformed_lines_raise_value_error(line: str) -> None:
    """The loader (next commit) must catch exactly one exception type to spot bad lines."""
    with pytest.raises(ValueError):
        decode_entry(line)
