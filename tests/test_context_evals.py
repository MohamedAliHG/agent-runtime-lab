"""The context eval's world and check (examples/context_evals.py).

- The reports are the same on every run, and exactly one line is the incident:
  on day 7, in time order.
- The check needs day 7 and the time, written any reasonable way (day 7, the
  date, 2:32 PM, gpt-oss's U+2011 hyphen), and nothing else: a check that
  rejects right answers measures the check, not the agent (M6).
- inputs_per_call reads each finished call's measured input tokens.
- make_view builds what --keep and --cap ask for: nothing, either, or clear then cap.
- trajectory lists every tool call, with its arguments by name (an empty one shows
  as ''), and what came back: a size, an error, or nothing; and what the model wrote.
- --notes adds one sentence to the system prompt, after a space.
- The latency task (M8c): its answer key is read from the files, one check per day.
  A day's check needs ONE line naming that day and its highest latency, because
  several days share a value: the bare number would pass for the wrong day.
- kept_latencies reads a summary the same way: which facts it still carries.
"""

import pytest
from context_evals import (
    INCIDENT,
    SYSTEM_PROMPT,
    highest_latencies,
    inputs_per_call,
    kept_latencies,
    latency_task,
    make_view,
    names_highest,
    names_the_incident,
    reports,
    summaries,
    system_prompt,
    trajectory,
)

from agentruntimelab.agent import TurnResult
from agentruntimelab.context import cap_results, clear_old_results
from agentruntimelab.events import (
    CompactionStarted,
    ContextCompacted,
    Event,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
)
from agentruntimelab.messages import (
    AssistantMessage,
    Message,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)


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
        "2026\u201111\u201107\u202f14:32",  # date and time apart by a narrow no-break space
        "2026-11-07\u00a014:32",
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


def three_reads() -> list[Message]:
    messages: list[Message] = [UserMessage("go")]
    for n in range(1, 4):
        call = ToolCall(id=f"r{n}", name="read_file", arguments={"path": f"day-{n}"})
        messages.append(AssistantMessage(tool_calls=(call,)))
        messages.append(ToolResultMessage(call_id=f"r{n}", content=f"{n}" * 300, name="read_file"))
    return messages


def test_without_flags_the_view_shows_everything() -> None:
    assert make_view(None, None)(three_reads()) == three_reads()


def test_the_flags_build_clear_then_cap() -> None:
    messages = three_reads()

    assert make_view(1, None)(messages) == clear_old_results(1)(messages)
    assert make_view(None, 100)(messages) == cap_results(100)(messages)
    assert make_view(1, 100)(messages) == cap_results(100)(clear_old_results(1)(messages))


def test_trajectory_shows_each_call_and_what_came_back() -> None:
    listing = ToolCall(id="l1", name="list_files", arguments={})
    wrong = ToolCall(id="r1", name="read_file", arguments={"path": "reports/day1.log"})
    right = ToolCall(id="r2", name="read_file", arguments={"path": "reports/day-01.log"})
    pending = ToolCall(id="r3", name="read_file", arguments={"path": "reports/day-02.log"})
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(tool_calls=(listing,)),
        ToolResultMessage(call_id="l1", content="a" * 152, name="list_files"),
        AssistantMessage("day-01: no E-4471.", tool_calls=()),
        AssistantMessage(tool_calls=(wrong, right)),
        ToolResultMessage(
            call_id="r1", content="FileNotFoundError: no such file", name="read_file", is_error=True
        ),
        ToolResultMessage(call_id="r2", content="b" * 2_150, name="read_file"),
        AssistantMessage(tool_calls=(pending,)),
        AssistantMessage(""),
    ]

    assert trajectory(messages) == [
        "list_files() → 152 chars",
        "said: 'day-01: no E-4471.'",
        "read_file(path='reports/day1.log') → ERROR FileNotFoundError: no such file",
        "read_file(path='reports/day-01.log') → 2,150 chars",
        "read_file(path='reports/day-02.log') → no result",
    ]


def test_trajectory_shows_an_empty_argument_so_it_can_be_noticed() -> None:
    """M8: list_files(path="") printed as list_files() hid what the model sent."""
    listing = ToolCall(id="l1", name="list_files", arguments={"path": "", "recursive": False})
    messages: list[Message] = [
        AssistantMessage(tool_calls=(listing,)),
        ToolResultMessage(call_id="l1", content="x" * 10, name="list_files"),
    ]

    assert trajectory(messages) == ["list_files(path='', recursive=False) → 10 chars"]


def test_a_run_without_tool_calls_shows_only_what_the_model_said() -> None:
    assert trajectory([UserMessage("go"), AssistantMessage("I don't know.")]) == [
        'said: "I don\'t know."'
    ]
    assert trajectory([UserMessage("go"), AssistantMessage("")]) == []  # the empty answer


def test_notes_add_one_sentence_to_the_system_prompt() -> None:
    assert system_prompt(notes=False) == SYSTEM_PROMPT
    with_notes = system_prompt(notes=True)
    assert with_notes.startswith(SYSTEM_PROMPT + " ")  # the missing space of M7
    assert "cleared" in with_notes  # the model is told why it should write notes


# --- the latency task (M8c) ------------------------------------------------------------


def latencies_in(text: str) -> list[int]:
    return [int(row.rsplit("latency=", 1)[1].removesuffix("ms")) for row in text.splitlines()]


def test_the_answer_key_is_each_files_highest_latency() -> None:
    files = reports(30)

    highest = highest_latencies(files)

    assert list(highest) == list(range(1, 9))
    for day, latency in highest.items():
        assert latency == max(latencies_in(files[f"reports/day-{day:02d}.log"]))
    assert highest[7] == 30001  # the incident is day 7's highest
    assert len(set(highest.values())) < 8  # days share values: why a check needs the day


def test_the_task_has_one_check_per_day_and_passes_the_right_answer() -> None:
    files = reports(30)
    highest = highest_latencies(files)
    right = "\n".join(f"reports/day-{d:02d}.log: {ms} ms" for d, ms in highest.items())

    task = latency_task(files)

    assert list(task.checks) == [f"day-{d:02d}" for d in range(1, 9)]
    assert all(check(answer(right)) for check in task.checks.values())
    assert not any(check(answer("I could not read the reports.")) for check in task.checks.values())


@pytest.mark.parametrize(
    ("text", "day", "latency"),
    [
        ("reports/day-01.log: 393 ms", 1, 393),
        ("| day-01.log | 393ms |", 1, 393),  # a table row, no space before ms
        ("Day 1 – 393 ms", 1, 393),
        ("day‑07.log → 30,001 ms", 7, 30001),  # gpt-oss's hyphen, a comma
        ("day-07: 30\u202f001 ms", 7, 30001),  # gpt-oss's narrow no-break space
        ("2026-11-03 had 381 ms at most", 3, 381),
        ("- day-02.log: 393 ms\n- day-03.log: 381 ms", 3, 381),
    ],
)
def test_a_day_passes_when_one_line_names_it_and_its_latency(
    text: str, day: int, latency: int
) -> None:
    assert names_highest(text, day, latency) is True


@pytest.mark.parametrize(
    ("text", "day", "latency"),
    [
        ("day-02.log: 393 ms", 1, 393),  # the right value, on another day's line
        ("day-01.log: 392 ms", 1, 393),
        ("day-01.log: 1393 ms", 1, 393),  # inside a larger number
        ("day-01.log: 3930 ms", 1, 393),
        ("day-01.log\n393 ms", 1, 393),  # on different lines
        ("day-11.log: 393 ms", 1, 393),
        ("393 ms", 1, 393),  # no day at all
        ("today 1: 393 ms", 1, 393),
        ("day-01, day-02: 393,381 ms", 1, 393),  # ambiguous: read as 393381
    ],
)
def test_a_day_fails_without_its_value_on_its_own_line(text: str, day: int, latency: int) -> None:
    assert names_highest(text, day, latency) is False


def test_kept_latencies_lists_the_days_a_summary_still_carries() -> None:
    highest = {1: 393, 2: 393, 3: 381}
    summary = "Read day-01 (max 393 ms) and day-03 (max 381 ms).\nday-02: max 390 ms."

    assert kept_latencies(summary, highest) == [1, 3]  # day-02's value was lost
    assert kept_latencies("day-03: 381 ms\nday-01: 393 ms", highest) == [1, 3]  # by day
    assert kept_latencies("", highest) == []


def test_summaries_are_read_from_the_log_in_order() -> None:
    events: list[Event] = [
        CompactionStarted(3),
        ContextCompacted(3, "first", Usage(10, 1)),
        CompactionStarted(7),
        ContextCompacted(7, "second", Usage(10, 1)),
    ]

    assert summaries(events) == ["first", "second"]
    assert summaries([]) == []
