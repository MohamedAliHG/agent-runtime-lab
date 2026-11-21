"""Measure the demo agent: run each task several times against Groq, then summarize.

Usage:
    export GROQ_API_KEY=...
    uv run python examples/evals.py                          # every task, 5 runs each
    uv run python examples/evals.py --task chain --repeats 10
    uv run python examples/evals.py --model MODEL                # compare another model
    uv run python examples/evals.py --max-tokens 20000          # stop once 20k are spent

Ctrl-C stops the suite and still summarizes the runs that finished.
"""

import argparse
import math
import os
import re
import sys

from demo_tools import TOOLS

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.evals import (
    Check,
    Cost,
    RunResult,
    Task,
    TaskSummary,
    called,
    run_suite,
    summarize,
    tool_calls,
)
from agentruntimelab.providers.groq import GroqProvider

DEFAULT_MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are a concise, helpful assistant. Use your tools when they help."
# What models put between digit groups: 8,381  8 381 (thin or no-break space)  8{,}381  8,\!381
GROUP_SEPARATOR = re.compile(r"(?<=\d)(?:,|\{,\}|\\[,!]|[ \u00a0\u2009\u202f])+(?=\d{3}(?!\d))")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def mentions_number(expected: float) -> Check:
    """A check: the answer contains `expected`, however its digit groups are separated."""

    def check(result: TurnResult) -> bool:
        text = GROUP_SEPARATOR.sub("", result.text)
        numbers = [float(number) for number in NUMBER.findall(text)]
        return any(math.isclose(number, expected) for number in numbers)

    return check


TASKS = [
    Task(
        "multiply",
        "What is 1234.5 × 6789?",
        checks={"answer": mentions_number(8381020.5), "used_multiply": called("multiply")},
    ),
    Task(
        "chain",
        "What is 3.7 × 2.9, squared?",
        checks={"answer": mentions_number(115.1329), "used_multiply": called("multiply")},
    ),
    Task(
        "time_tokyo",
        "What time is it in Tokyo right now?",
        checks={"asked_tokyo": called("get_current_time", timezone="Asia/Tokyo")},
    ),
    Task(
        "no_tool",
        "What is the capital of France?",
        checks={"answer": lambda r: "Paris" in r.text, "no_tools": lambda r: not tool_calls(r)},
    ),
]


def short(text: str, limit: int = 70) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "..."


def describe_cost(cost: Cost) -> str:
    failed = f" ({cost.failed_calls} failed)" if cost.failed_calls else ""
    tokens = f"{cost.tokens.input_tokens}/{cost.tokens.output_tokens}"
    return f"calls={cost.model_calls}{failed} tools={cost.tool_calls} tokens={tokens}"


def print_run(number: int, run: RunResult) -> None:
    """One line per run, with its cost; a failure shows what failed and what was said."""
    line = f"{run.task:<12} #{number:<3} {run.outcome.upper():<6} {describe_cost(run.cost):<44}"
    if run.outcome == "fail":
        failed = ", ".join(name for name, ok in run.checks.items() if not ok)
        answer = run.result.text if run.result is not None else ""
        line += f" {failed} ✗  → {short(answer)!r}"
    elif run.outcome == "error":
        line += f" {short(run.error or '')}"
    print(line)


def print_summary(summaries: list[TaskSummary]) -> None:
    print(
        f"\n{'task':<12} {'passed':<7} {'95% interval':<13} {'errors':<7} "
        f"{'tokens in/out':<14} {'failed calls':<13} checks"
    )
    for summary in summaries:
        low, high = summary.interval
        passed = f"{summary.passed}/{summary.graded}"
        interval = f"{low:.0%}–{high:.0%}"
        tokens = f"{summary.cost.tokens.input_tokens}/{summary.cost.tokens.output_tokens}"
        checks = ", ".join(
            f"{name} {count}/{summary.graded}" for name, count in summary.check_passes.items()
        )
        print(
            f"{summary.task:<12} {passed:<7} {interval:<13} {summary.errors:<7} "
            f"{tokens:<14} {summary.cost.failed_calls:<13} {checks}"
        )


def total_tokens(cost: Cost) -> int:
    return cost.tokens.input_tokens + cost.tokens.output_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the demo eval suite against Groq.")
    parser.add_argument("--repeats", type=int, default=5, help="runs per task (default 5)")
    parser.add_argument("--model", default=os.environ.get("GROQ_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--task",
        action="append",
        choices=[task.name for task in TASKS],
        help="run only this task (repeatable)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="stop starting runs once this many tokens (in + out) are spent",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set.")
    tasks = [task for task in TASKS if args.task is None or task.name in args.task]
    provider = GroqProvider(api_key=api_key, model=args.model)  # stateless: safe to share

    def make_agent() -> Agent:
        return Agent(provider, system_prompt=SYSTEM_PROMPT, tools=TOOLS)

    print(f"{len(tasks)} tasks × {args.repeats} runs with {args.model}\n")
    runs: list[RunResult] = []
    spent = Cost()
    try:
        for index, run in enumerate(run_suite(tasks, make_agent, args.repeats)):
            print_run(index % args.repeats + 1, run)
            runs.append(run)
            spent += run.cost
            if args.max_tokens is not None and total_tokens(spent) >= args.max_tokens:
                print(f"\nToken budget reached ({total_tokens(spent)} >= {args.max_tokens}).")
                break
    except KeyboardInterrupt:
        print("\nInterrupted: the summary covers the runs that finished.")
    print_summary(summarize(runs))
    print(f"\nsuite: {len(runs)} runs, {describe_cost(spent)}")


if __name__ == "__main__":
    main()
