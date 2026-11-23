"""The context eval's world and check (examples/context_evals.py).

- The reports are the same on every run, and exactly one line is the incident:
  on day 7, in time order.
- The check needs day 7 and the time, written any reasonable way (day 7, the
  date, 2:32 PM, gpt-oss's U+2011 hyphen), and nothing else: a check that
  rejects right answers measures the check, not the agent (M6).
- inputs_per_call reads each finished call's measured input tokens.
"""

import pytest
from context_evals import INCIDENT, inputs_per_call, names_the_incident, reports

from agentruntimelab.agent import TurnResult
from agentruntimelab.events import Event, ModelCallFailed, ModelCallFinished, ModelCallStarted
from agentruntimelab.messages import AssistantMessage, ModelResponse, Usage


def answer(text: str) -> TurnResult:
    return TurnResult(text, "end_turn", Usage(1, 1), ())


def test_the_reports_are_the_same_every_time() -> None:
    assert reports(30) == reports(30)


def test_exactly_one_line_is_the_incident_on_day_7_in_time_order() -> None:
    files = reports(30)

    holding = [path for path, text in files.items() if "E-4471" in text]
    assert holding == ["reports/day-07.log"]
    rows = files["reports/day-07.log"].splitlines()
    assert rows.count(INCIDENT) == 1
    times = [row.split()[1] for row in rows]
    assert times == sorted(times)


def test_every_file_has_the_lines_asked_for() -> None:
    files = reports(40)

    assert len(files) == 8
    for path, text in files.items():
        extra = 1 if path == "reports/day-07.log" else 0
        assert len(text.splitlines()) == 40 + extra


@pytest.mark.parametrize(
    "text",
    [
        "reports/day-07.log, at 14:32.",
        "day‑07.log at 14:32",  # gpt-oss's non-breaking hyphen
        "Day 7, 14:32",
        "DAY-07 14:32.",
        "day07 at 14:32",
        "It was on 2026-11-07 at 2:32 PM",
        "November 7 at 14:32 UTC",
        "Nov. 7, 2:32 p.m.",
    ],
)
def test_the_check_accepts_the_fact_however_it_is_written(text: str) -> None:
    """The eval asks "did it find the fact?", not "did it copy the file name?"."""
    assert names_the_incident(answer(text)) is True


@pytest.mark.parametrize(
    "text",
    [
        "day-07.log",  # no time
        "day-06.log at 14:32",
        "day-17.log at 14:32",
        "day 70 at 14:32",
        "Nov 17 at 14:32",
        "2026-11-17 14:32",
        "today 7 at 14:32",
        "holiday 7 at 14:32",
        "day-07.log at 14:31",
        "day-07.log at 14:325",
        "day-07 at 114:32",
        "day-07 at 12:32 PM",
    ],
)
def test_the_check_rejects_a_wrong_day_or_time(text: str) -> None:
    assert names_the_incident(answer(text)) is False


def test_inputs_per_call_reads_finished_calls_only() -> None:
    def finished(step: int, tokens: int) -> ModelCallFinished:
        response = ModelResponse(AssistantMessage("x"), Usage(tokens, 1), "end_turn")
        return ModelCallFinished(step, response)

    events: list[Event] = [
        ModelCallStarted(1),
        finished(1, 500),
        ModelCallStarted(2),
        ModelCallFailed(2, "ModelError", "rate limited", 429, retryable=True),
        ModelCallStarted(2),
        finished(2, 1800),
    ]

    assert inputs_per_call(events) == [500, 1800]
