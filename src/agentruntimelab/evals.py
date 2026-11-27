"""Evals: run tasks several times with fresh agents, grade every run, summarize."""

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.events import (
    CompactionFailed,
    CompactionStarted,
    ContextCompacted,
    Event,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    ToolCallStarted,
)
from agentruntimelab.messages import AssistantMessage, ToolCall, ToolResultMessage, Usage

Check = Callable[[TurnResult], bool]
Outcome = Literal["pass", "fail", "error"]

Z_95 = 1.96  # 95% of a normal distribution lies within 1.96 standard deviations


@dataclass(frozen=True)
class Task:
    """One input for the agent, and the checks its turn must pass."""

    name: str
    prompt: str
    checks: Mapping[str, Check]


@dataclass(frozen=True)
class Cost:
    """What a run spent, red from its events. Failed calls report no tokens: a lower bound."""

    tokens: Usage = Usage()
    model_calls: int = 0  # attempts, retries included
    failed_calls: int = 0  # attempts that raised
    tool_calls: int = 0
    compactions: int = 0  # summaries written; their calls are counted above

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(
            tokens=self.tokens + other.tokens,
            model_calls=self.model_calls + other.model_calls,
            failed_calls=self.failed_calls + other.failed_calls,
            tool_calls=self.tool_calls + other.tool_calls,
            compactions=self.compactions + other.compactions,
        )


@dataclass(frozen=True)
class RunResult:
    """One attempt at a task by a fresh agent, and how it was graded."""

    task: str
    outcome: Outcome
    checks: Mapping[str, bool]  # empty if the run errored
    result: TurnResult | None  # None if the run raised
    error: str | None  # what broke, if the run errored
    events: tuple[Event, ...]  # the agent's whole log, to see what happened

    @property
    def cost(self) -> Cost:
        return cost_of(self.events)


@dataclass(frozen=True)
class TaskSummary:
    """A task's runs, counted. The pass rate is passed / graded: errors don't count."""

    task: str
    passed: int
    graded: int  # passed + failed
    errors: int
    check_passes: Mapping[str, int]  # per check, over graded runs
    cost: Cost = Cost()  # over All runs: errors were paid for too

    @property
    def interval(self) -> tuple[float, float]:
        """Where the true pass rate probably is: the Wilson 95% interval."""
        return wilson(self.passed, self.graded)


def wilson(successes: int, trials: int) -> tuple[float, float]:
    """Where the true rate probably is, given successes out of trials (95%)."""
    if trials == 0:
        return (0.0, 1.0)
    n, p, z = trials, successes / trials, Z_95
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (max(0.0, center - spread), min(1.0, center + spread))


def run_suite(
    tasks: Sequence[Task], make_agent: Callable[[], Agent], repeats: int = 5
) -> Iterator[RunResult]:
    """Run every task `repeats` times, each with a fresh agent; yield each run as it ends."""
    for task in tasks:
        for _ in range(repeats):
            yield _run(task, make_agent())


def summarize(runs: Iterable[RunResult]) -> list[TaskSummary]:
    """One summary per task, in the order the tasks first appear."""
    by_task: dict[str, list[RunResult]] = {}
    for run in runs:
        by_task.setdefault(run.task, []).append(run)
    return [_summary(task, task_runs) for task, task_runs in by_task.items()]


def _run(task: Task, agent: Agent) -> RunResult:
    try:
        result = agent.send(task.prompt)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return RunResult(task.name, "error", {}, None, error, agent.log.events)
    checks: dict[str, bool] = {}
    for name, check in task.checks.items():
        try:
            checks[name] = check(result)
        except Exception as exc:
            error = f"check {name!r} raised {type(exc).__name__}: {exc}"
            return RunResult(task.name, "error", {}, result, error, agent.log.events)
    outcome: Outcome = "pass" if all(checks.values()) else "fail"
    return RunResult(task.name, outcome, checks, result, None, agent.log.events)


def _summary(task: str, runs: list[RunResult]) -> TaskSummary:
    graded = [run for run in runs if run.outcome != "error"]
    check_passes: dict[str, int] = {}
    for run in graded:
        for name, ok in run.checks.items():
            check_passes[name] = check_passes.get(name, 0) + int(ok)
    return TaskSummary(
        task,
        passed=sum(run.outcome == "pass" for run in graded),
        graded=len(graded),
        errors=len(runs) - len(graded),
        check_passes=check_passes,
        cost=sum((run.cost for run in runs), Cost()),
    )


def tool_calls(result: TurnResult) -> list[ToolCall]:
    """Every tool call the agent asked for in this turn, in order."""
    return [
        call
        for message in result.messages
        if isinstance(message, AssistantMessage)
        for call in message.tool_calls
    ]


def executed(result: TurnResult) -> list[ToolCall]:
    """The calls whose result was not an error: what happened, not what was asked for."""
    succeeded = {
        message.call_id
        for message in result.messages
        if isinstance(message, ToolResultMessage) and not message.is_error
    }
    return [call for call in tool_calls(result) if call.id in succeeded]


def called(name: str, **arguments: object) -> Check:
    """A check: some call to `name` had at least these arguments (others may be anything)"""

    def check(result: TurnResult) -> bool:
        return any(
            call.name == name
            and all(
                key in call.arguments and call.arguments[key] == value
                for key, value in arguments.items()
            )
            for call in tool_calls(result)
        )

    return check


def cost_of(events: Iterable[Event]) -> Cost:
    """Count what these events spent: attempts, failures, tool calls, tokens.

    A summary call is a model call: it is paid for and rate-limited the same way."""
    cost = Cost()
    for event in events:
        match event:
            case ModelCallStarted() | CompactionStarted():
                cost += Cost(model_calls=1)
            case ModelCallFailed() | CompactionFailed():
                cost += Cost(failed_calls=1)
            case ModelCallFinished(response=response):
                cost += Cost(tokens=response.usage)
            case ContextCompacted(usage=usage):
                cost += Cost(tokens=usage, compactions=1)
            case ToolCallStarted():
                cost += Cost(tool_calls=1)
    return cost
