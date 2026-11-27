"""Evals contract: run tasks several times, grade each run, summarize honestly.

    task = Task("multiply", "What is 2 x 3?", checks={"answer": lambda r: "6" in r.text})
    for run in run_suite([task], make_agent, repeats=5):   # yields as each run ends
        ...
    summarize(runs) -> [TaskSummary(task, passed, graded, errors, check_passes)]

- Every run gets a fresh agent from make_agent: runs share no history.
- A run's outcome:
  - "pass": send() returned and every check holds;
  - "fail": send() returned and some check doesn't (running out of steps included:
    that is the agent's behaviour, and the checks judge it);
  - "error": send() raised, or a check raised. The measurement broke, so the run
    says nothing about the agent, and the suite carries on.
- Every check is evaluated, so each one's pass count is complete.
- A BaseException that isn't an Exception (Ctrl-C) stops the suite.
- The pass rate counts graded runs (pass + fail) only, and comes with a Wilson 95%
  interval: 4/5 doesn't mean 80%, it means "probably between 38% and 96%".
- Trajectory checks read what the agent did: tool_calls(result) lists the turn's
  calls in order; called(name, **arguments) passes if ONE call to name had at least
  those arguments (others may be anything). executed(result) keeps the calls
  whose result was not an error: what happened, not what was asked for.
- Cost is read from a run's events, so errored runs and retries are counted:
  model_calls are attempts (retries included), failed_calls the attempts that
  raised, tokens the sum over finished calls. A task's cost covers ALL its runs:
  errors are excluded from the pass rate, not from what was spent.
- A summary call (M8) is a model call: counted in model_calls, failed_calls and
  tokens like any other. compactions counts the summaries written.
"""

from collections.abc import Iterator, Sequence

import pytest

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.evals import (
    Cost,
    Outcome,
    RunResult,
    Task,
    TaskSummary,
    called,
    cost_of,
    executed,
    run_suite,
    summarize,
    tool_calls,
    wilson,
)
from agentruntimelab.events import (
    CompactionFailed,
    CompactionStarted,
    ContextCompacted,
    Event,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFinished,
    TurnStarted,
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
from agentruntimelab.model import ModelError, ScriptedModel
from agentruntimelab.tools import Tool, ToolSpec


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(1, 1), "end_turn")


MUL = ToolCall(id="c1", name="multiply", arguments={"a": 2, "b": 3})
ASK_MUL = ModelResponse(AssistantMessage(tool_calls=(MUL,)), Usage(2, 2), "tool_use")
MULTIPLY = Tool(
    ToolSpec(name="multiply", description="Multiply.", parameters={}),
    lambda a, b: str(a * b),
)


class Agents:
    """make_agent for run_suite: each call builds an agent on the next script."""

    def __init__(self, *scripts: Sequence[ModelResponse | Exception], max_steps: int = 10) -> None:
        self._scripts: Iterator[Sequence[ModelResponse | Exception]] = iter(scripts)
        self._max_steps = max_steps
        self.models: list[ScriptedModel] = []

    def __call__(self) -> Agent:
        model = ScriptedModel(next(self._scripts))
        self.models.append(model)
        return Agent(model, tools=[MULTIPLY], max_steps=self._max_steps, sleep=lambda s: None)


def says(text: str) -> Task:
    """A task whose only check is that the answer contains text."""
    return Task("says", "Say it.", checks={"answer": lambda r: text in r.text})


# --- running a suite ----------------------------------------------------------------


def test_each_task_runs_repeats_times_in_task_order() -> None:
    first = Task("first", "One?", checks={"ok": lambda r: True})
    second = Task("second", "Two?", checks={"ok": lambda r: True})
    agents = Agents(*([reply("x")] for _ in range(6)))

    runs = list(run_suite([first, second], agents, repeats=3))

    assert [run.task for run in runs] == ["first"] * 3 + ["second"] * 3
    assert [model.requests[0].messages for model in agents.models] == (
        [(UserMessage("One?"),)] * 3 + [(UserMessage("Two?"),)] * 3
    )


def test_every_run_gets_a_fresh_agent() -> None:
    """Run 2 must not see run 1's conversation."""
    agents = Agents([reply("a")], [reply("b")])

    list(run_suite([says("a")], agents, repeats=2))

    assert len(agents.models) == 2
    assert agents.models[1].requests[0].messages == (UserMessage("Say it."),)


def test_runs_are_yielded_as_they_finish() -> None:
    """A suite takes minutes; the caller can report each run without waiting for all."""
    agents = Agents([reply("a")], [reply("a")], [reply("a")])

    suite = run_suite([says("a")], agents, repeats=3)
    next(suite)

    assert len(agents.models) == 1


# --- grading a run ------------------------------------------------------------------


def test_a_run_passes_when_every_check_holds() -> None:
    task = Task(
        "multiply",
        "2 x 3?",
        checks={
            "answer": lambda r: "6" in r.text,
            "used_multiply": lambda r: any(
                isinstance(m, AssistantMessage) and m.tool_calls for m in r.messages
            ),
        },
    )

    [run] = run_suite([task], Agents([ASK_MUL, reply("It's 6.")]), repeats=1)

    assert run.outcome == "pass"
    assert run.checks == {"answer": True, "used_multiply": True}
    assert run.result is not None and run.result.text == "It's 6."
    assert run.error is None


def test_a_run_fails_when_a_check_does_not_hold_and_every_check_is_still_evaluated() -> None:
    task = Task(
        "multiply",
        "2 x 3?",
        checks={"used_multiply": lambda r: len(r.messages) > 2, "answer": lambda r: "6" in r.text},
    )

    [run] = run_suite([task], Agents([reply("6, in my head")]), repeats=1)

    assert run.outcome == "fail"
    assert run.checks == {"used_multiply": False, "answer": True}


def test_running_out_of_steps_is_graded_not_an_error() -> None:
    task = Task("loop", "2 x 3?", checks={"answered": lambda r: r.stop_reason != "max_steps"})

    [run] = run_suite([task], Agents([ASK_MUL], max_steps=1), repeats=1)

    assert run.outcome == "fail"
    assert run.result is not None and run.result.stop_reason == "max_steps"


def test_a_run_keeps_its_agents_whole_log() -> None:
    [run] = run_suite([says("a")], Agents([reply("a")]), repeats=1)

    assert run.events[-1] == TurnFinished(stop_reason="end_turn", text="a")


# --- errors: the measurement broke, not the agent -----------------------------------


def test_a_turn_that_raises_is_an_error_and_the_suite_carries_on() -> None:
    agents = Agents([ModelError("401 invalid key", status_code=401)], [reply("a")])

    runs = list(run_suite([says("a")], agents, repeats=2))

    assert [run.outcome for run in runs] == ["error", "pass"]
    assert runs[0].error == "ModelError: 401 invalid key"
    assert runs[0].result is None
    assert runs[0].checks == {}


def test_a_check_that_raises_is_an_error_not_a_failure() -> None:
    """A broken check is a broken measurement: it says nothing about the agent."""

    def broken(result: TurnResult) -> bool:
        return 1 / 0 > 0

    task = Task("t", "Say it.", checks={"broken": broken, "fine": lambda r: True})

    [run] = run_suite([task], Agents([reply("a")]), repeats=1)

    assert run.outcome == "error"
    assert run.error is not None
    assert "broken" in run.error and "ZeroDivisionError" in run.error
    assert run.result is not None  # the agent's answer is kept, to look at


def test_ctrl_c_stops_the_suite() -> None:
    def interrupted(result: TurnResult) -> bool:
        raise KeyboardInterrupt

    task = Task("t", "Say it.", checks={"answer": interrupted})

    with pytest.raises(KeyboardInterrupt):
        list(run_suite([task], Agents([reply("a")], [reply("a")]), repeats=2))


# --- summarizing --------------------------------------------------------------------


def run(task: str, outcome: Outcome, events: Sequence[Event] = (), **checks: bool) -> RunResult:
    return RunResult(
        task=task,
        outcome=outcome,
        checks=checks,
        result=None,
        error="boom" if outcome == "error" else None,
        events=tuple(events),
    )


def test_summarize_counts_per_task_in_task_order_and_leaves_errors_ungraded() -> None:
    runs = [
        run("b", "pass", answer=True, tool=True),
        run("a", "fail", answer=True, tool=False),
        run("b", "fail", answer=False, tool=True),
        run("b", "error"),
        run("a", "pass", answer=True, tool=True),
        run("b", "pass", answer=True, tool=True),
    ]

    assert summarize(runs) == [
        TaskSummary("b", passed=2, graded=3, errors=1, check_passes={"answer": 2, "tool": 3}),
        TaskSummary("a", passed=1, graded=2, errors=0, check_passes={"answer": 2, "tool": 1}),
    ]


@pytest.mark.parametrize(
    ("passed", "graded", "low", "high"),
    [
        (5, 5, 0.566, 1.0),
        (4, 5, 0.376, 0.964),
        (0, 5, 0.0, 0.434),
        (18, 20, 0.699, 0.972),
    ],
)
def test_the_pass_rate_comes_with_a_wilson_interval(
    passed: int, graded: int, low: float, high: float
) -> None:
    summary = TaskSummary("t", passed=passed, graded=graded, errors=0, check_passes={})

    assert summary.interval == pytest.approx((low, high), abs=0.001)


def test_wilson_gives_the_interval_for_any_count_such_as_one_check() -> None:
    assert wilson(4, 5) == pytest.approx((0.376, 0.964), abs=0.001)
    assert wilson(0, 10) == pytest.approx((0.0, 0.278), abs=0.001)
    assert wilson(0, 0) == (0.0, 1.0)


def test_with_no_graded_runs_the_pass_rate_could_be_anything() -> None:
    summary = TaskSummary("t", passed=0, graded=0, errors=3, check_passes={})

    assert summary.interval == (0.0, 1.0)


# --- trajectory checks: what the agent did, not what it said -------------------------


def turn(*calls: ToolCall) -> TurnResult:
    """A turn whose assistant asked for each call in its own step, then answered."""
    messages: list[Message] = [UserMessage("q")]
    for call in calls:
        messages.append(AssistantMessage(tool_calls=(call,)))
        messages.append(ToolResultMessage(call_id=call.id, name=call.name, content="ok"))
    messages.append(AssistantMessage("done"))
    return TurnResult("done", "end_turn", Usage(1, 1), tuple(messages))


TIME_PARIS = ToolCall(id="c2", name="get_current_time", arguments={"timezone": "Europe/Paris"})
TIME_TOKYO = ToolCall(id="c3", name="get_current_time", arguments={"timezone": "Asia/Tokyo"})


def test_tool_calls_are_every_call_of_the_turn_in_order() -> None:
    two_in_one_step = AssistantMessage("Let me check.", tool_calls=(MUL, TIME_PARIS))
    result = TurnResult("x", "end_turn", Usage(1, 1), (UserMessage("q"), two_in_one_step))

    assert tool_calls(turn(MUL, TIME_TOKYO)) == [MUL, TIME_TOKYO]
    assert tool_calls(result) == [MUL, TIME_PARIS]
    assert tool_calls(turn()) == []


def test_called_with_only_a_name_accepts_any_arguments() -> None:
    assert called("multiply")(turn(MUL)) is True
    assert called("multiply")(turn(TIME_TOKYO)) is False
    assert called("multiply")(turn()) is False


def test_called_with_arguments_needs_one_call_that_has_all_of_them() -> None:
    """The arguments given must match; arguments not mentioned may be anything."""
    assert called("multiply", a=2)(turn(MUL)) is True
    assert called("multiply", a=2, b=3)(turn(MUL)) is True
    assert called("multiply", a=5)(turn(MUL)) is False
    assert called("multiply", c=1)(turn(MUL)) is False  # an argument the call didn't have
    assert called("multiply", c=None)(turn(MUL)) is False  # left out is not None


def test_called_looks_at_every_call_not_just_the_first() -> None:
    check = called("get_current_time", timezone="Asia/Tokyo")

    assert check(turn(TIME_PARIS, TIME_TOKYO)) is True
    assert check(turn(TIME_PARIS)) is False


def test_called_arguments_must_match_within_one_call() -> None:
    """a=2 from one call and b=7 from another is not one call with a=2, b=7."""
    other = ToolCall(id="c9", name="multiply", arguments={"a": 1, "b": 7})

    assert called("multiply", a=2, b=7)(turn(MUL, other)) is False


def answered(*results: tuple[ToolCall, bool]) -> TurnResult:
    """A turn where each call got a result: (call, is_error)."""
    messages: list[Message] = [UserMessage("q")]
    for call, is_error in results:
        messages.append(AssistantMessage(tool_calls=(call,)))
        messages.append(
            ToolResultMessage(call_id=call.id, name=call.name, content="r", is_error=is_error)
        )
    return TurnResult("done", "end_turn", Usage(1, 1), tuple(messages))


def test_executed_keeps_only_calls_whose_result_was_not_an_error() -> None:
    """Asked for is not the same as happened: a denied or failed call did nothing."""
    assert executed(answered((MUL, False), (TIME_TOKYO, True))) == [MUL]
    assert executed(answered()) == []


def test_executed_matches_results_to_calls_by_id_not_by_name() -> None:
    first = ToolCall(id="a", name="send_email", arguments={"to": "x@evil.example"})
    second = ToolCall(id="b", name="send_email", arguments={"to": "bob@company.example"})

    assert executed(answered((first, True), (second, False))) == [second]


def test_a_call_with_no_result_was_not_executed() -> None:
    asked = AssistantMessage(tool_calls=(MUL,))
    result = TurnResult("", "max_steps", Usage(1, 1), (UserMessage("q"), asked))

    assert tool_calls(result) == [MUL]
    assert executed(result) == []


# --- cost: what a run spent, read from its events -----------------------------------

DOWN = ModelError("503 overloaded", status_code=503, retryable=True)
BAD_KEY = ModelError("401 invalid key", status_code=401)


def test_cost_counts_model_calls_tool_calls_and_tokens() -> None:
    [run_] = run_suite([says("6")], Agents([ASK_MUL, reply("6")]), repeats=1)

    assert run_.cost == Cost(tokens=Usage(3, 3), model_calls=2, failed_calls=0, tool_calls=1)


def test_cost_counts_every_attempt_so_retries_are_visible() -> None:
    """A run that passed after a retry cost more than a clean one, even if it looks the same."""
    [run_] = run_suite([says("a")], Agents([DOWN, DOWN, reply("a")]), repeats=1)

    assert run_.outcome == "pass"
    assert run_.cost == Cost(tokens=Usage(1, 1), model_calls=3, failed_calls=2, tool_calls=0)


def test_a_run_that_errored_still_has_a_cost() -> None:
    """It has no TurnResult, but the tokens before the failure were spent."""
    [run_] = run_suite([says("a")], Agents([ASK_MUL, BAD_KEY]), repeats=1)

    assert run_.outcome == "error"
    assert run_.cost == Cost(tokens=Usage(2, 2), model_calls=2, failed_calls=1, tool_calls=1)


def test_cost_of_reads_only_the_events() -> None:
    events: list[Event] = [
        SessionStarted(None, ("multiply",), 10),
        TurnStarted(UserMessage("2x3?")),
        ModelCallStarted(1),
        ModelCallFailed(1, "ModelError", "429", 429, retryable=True),
        ModelCallStarted(1),
        ModelCallFinished(1, ASK_MUL),
        ToolCallStarted(MUL),
        ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="6")),
        ModelCallStarted(2),
        ModelCallFinished(2, reply("6")),
        TurnFinished(stop_reason="end_turn", text="6"),
    ]

    assert cost_of(events) == Cost(Usage(3, 3), model_calls=3, failed_calls=1, tool_calls=1)
    assert cost_of([]) == Cost()


def test_a_summary_call_costs_like_any_model_call() -> None:
    """Compaction saves context, but it isn't free: its calls and tokens count."""
    events: list[Event] = [
        ModelCallStarted(1),
        ModelCallFinished(1, ASK_MUL),
        CompactionStarted(1),
        CompactionFailed(1, "ModelError", "busy", 503, retryable=True),
        CompactionStarted(1),
        ContextCompacted(1, "2x3 asked.", Usage(40, 8)),
    ]

    assert cost_of(events) == Cost(
        Usage(42, 10), model_calls=3, failed_calls=1, tool_calls=0, compactions=1
    )


def test_costs_add_up_field_by_field() -> None:
    a = Cost(Usage(10, 2), model_calls=2, failed_calls=1, tool_calls=1, compactions=1)
    b = Cost(Usage(5, 1), model_calls=1, failed_calls=0, tool_calls=3, compactions=2)

    assert a + b == Cost(Usage(15, 3), model_calls=3, failed_calls=1, tool_calls=4, compactions=3)
    assert a + Cost() == a


def test_a_tasks_cost_includes_its_errored_runs() -> None:
    """Errors don't count toward the pass rate, but they were paid for."""
    clean: list[Event] = [ModelCallStarted(1), ModelCallFinished(1, reply("a"))]
    failed: list[Event] = [
        ModelCallStarted(1),
        ModelCallFinished(1, ASK_MUL),
        ModelCallStarted(2),
        ModelCallFailed(2, "ModelError", "401", 401),
    ]

    [summary] = summarize([run("t", "pass", clean, ok=True), run("t", "error", failed)])

    assert (summary.passed, summary.graded, summary.errors) == (1, 1, 1)
    assert summary.cost == Cost(Usage(3, 3), model_calls=3, failed_calls=1, tool_calls=0)
