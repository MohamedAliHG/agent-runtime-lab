"""Context evals: what it costs when every model call resends the whole history.

Usage:
    export GROQ_API_KEY=...
    uv run python examples/context_evals.py --repeats 3              # the growth
    uv run python examples/context_evals.py --lines 400 --stuck      # the hard limit
    uv run python examples/context_evals.py --keep 1 --cap 4000      # with a view
    uv run python examples/context_evals.py --latency --compact 2000 # summaries

The agent searches eight days of logs for one error, or (--latency) reports each
day's highest latency. Each run prints the input tokens of every model call: watch
them grow as the files pile up in the history, and drop after a summary.
"""

import argparse
import os
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from evals import print_run, print_summary, short
from workspace import Workspace

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.context import Compaction, View, cap_results, chain, clear_old_results
from agentruntimelab.evals import Check, RunResult, Task, run_suite, summarize
from agentruntimelab.events import ContextCompacted, Event, ModelCallFinished
from agentruntimelab.messages import AssistantMessage, Message, ToolResultMessage
from agentruntimelab.model import ModelError, RetryPolicy
from agentruntimelab.providers.groq import GroqProvider
from agentruntimelab.state import fold

DEFAULT_MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are an on-call assistant. You can read the files in the workspace."
NOTES = (
    "Old tool results may be cleared to save space, so keep notes: whenever you have "
    "read a file, write one line saying what it contained, e.g. 'day-01: no E-4471.'"
)
DAYS = 8
INCIDENT = "2026-11-07 14:32 service=api status=500 code=E-4471 latency=30001ms"

DAY_7 = re.compile(r"\bday[-\s]?0?7\b|2026-11-07|\bnov(?:ember)?\.?\s+0?7\b", re.IGNORECASE)
TIME = re.compile(r"\b14:32\b|\b0?2:32\s*p\.?m\b", re.IGNORECASE)
LATENCY = re.compile(r"latency=(\d+)ms")


def reports(lines: int) -> dict[str, str]:
    """Eight days of logs, `lines` lines each; one line on day 7 is the incident."""
    rng = random.Random(0)  # the same files on every run
    files = {}
    for day in range(1, DAYS + 1):
        rows = []
        for i in range(lines):
            minute = i * 1440 // lines
            latency = rng.randrange(20, 400)
            rows.append(
                f"2026-11-{day:02d} {minute // 60:02d}:{minute % 60:02d} "
                f"service=api status=200 latency={latency}ms"
            )
        if day == 7:
            rows = sorted([*rows, INCIDENT])  # same date on every row: sorted by time
        files[f"reports/day-{day:02d}.log"] = "\n".join(rows) + "\n"
    return files


def plain(text: str) -> str:
    """gpt-oss's typography made plain: non-breaking hyphens, 30,001 or 30\u202f001."""
    text = text.replace("\u2011", "-").replace("\u2010", "-")
    return re.sub(r"(?<=\d)[,\u2009\u202f\u00a0](?=\d{3}(?!\d))", "", text)  # 30,001 only


def names_the_incident(result: TurnResult) -> bool:
    """The answer names day 7 and the time, however it writes them."""
    text = plain(result.text)
    return bool(DAY_7.search(text)) and bool(TIME.search(text))


def highest_latencies(files: dict[str, str]) -> dict[int, int]:
    """Each day's highest latency, read from the files themselves: the answer key."""
    return {
        day: max(int(ms) for ms in LATENCY.findall(files[f"reports/day-{day:02d}.log"]))
        for day in range(1, DAYS + 1)
    }


def names_highest(text: str, day: int, latency: int) -> bool:
    """One line names the day and its latency: days share values, so a bare number won't do."""
    day_pattern = re.compile(rf"\bday[-\s]?0?{day}\b|2026-11-0?{day}\b", re.IGNORECASE)
    latency_pattern = re.compile(rf"(?<!\d){latency}(?!\d)")
    return any(
        day_pattern.search(line) and latency_pattern.search(line)
        for line in plain(text).splitlines()
    )


def reports_highest(day: int, latency: int) -> Check:
    return lambda result: names_highest(result.text, day, latency)


def kept_latencies(summary: str, highest: dict[int, int]) -> list[int]:
    """The days whose highest latency a summary still names: does a fact survive?"""
    return [day for day, latency in highest.items() if names_highest(summary, day, latency)]


TASK = Task(
    "incident",
    "Which report in reports/ contains error code E-4471, and at what time? "
    "Read the reports one at a time, starting with day 1. "
    "Answer with the file name and the time.",
    checks={"names_the_incident": names_the_incident},
)

SEARCH_TASK = Task(  # the same question, without saying how: any tool may answer it
    "incident-search",
    "Which report in reports/ contains error code E-4471, and at what time? "
    "Answer with the file name and the time.",
    checks={"names_the_incident": names_the_incident},
)


def latency_task(files: dict[str, str]) -> Task:
    """Every file counts and nothing can be searched for: a summary must keep each fact."""
    checks = {
        f"day-{day:02d}": reports_highest(day, latency)
        for day, latency in highest_latencies(files).items()
    }
    return Task(
        "latency",
        "What is the highest latency in each report in reports/? "
        "Read the reports one at a time, starting with day 1. "
        "Answer with one line per report: the file name and its highest latency.",
        checks=checks,
    )


def system_prompt(notes: bool) -> str:
    return f"{SYSTEM_PROMPT} {NOTES}" if notes else SYSTEM_PROMPT


def inputs_per_call(events: Sequence[Event]) -> list[int]:
    """The input tokens of each model call that finished: the context's size, measured."""
    return [e.response.usage.input_tokens for e in events if isinstance(e, ModelCallFinished)]


def summaries(events: Sequence[Event]) -> list[str]:
    return [e.summary for e in events if isinstance(e, ContextCompacted)]


def characters(messages: Sequence[Message]) -> int:
    return sum(len(message.content) for message in messages)


def trajectory(messages: Sequence[Message]) -> list[str]:
    """Each tool call and what came back, from the full record: why a run went wrong."""
    results = {m.call_id: m for m in messages if isinstance(m, ToolResultMessage)}
    lines = []
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        if message.content:
            lines.append(f"said: {short(message.content, 70)!r}")
        for call in message.tool_calls:
            arguments = ", ".join(f"{name}={value!r}" for name, value in call.arguments.items())
            result = results.get(call.id)
            if result is None:
                outcome = "no result"
            elif result.is_error:
                outcome = f"ERROR {short(result.content, 50)}"
            else:
                outcome = f"{len(result.content):,} chars"
            lines.append(f"{call.name}({arguments}) → {outcome}")
    return lines


def make_view(keep: int | None, cap: int | None) -> View:
    """Clear old results first, then cap: a note keeps the size the tool really returned."""
    views = []
    if keep is not None:
        views.append(clear_old_results(keep))
    if cap is not None:
        views.append(cap_results(cap))
    return chain(*views)


def show_stuck_session(agent: Agent, task: Task) -> None:
    """One agent, two turns: does a trivial question still work after the big task?"""
    for text in [task.prompt, "Forget the reports. What is 2 + 2?"]:
        print(f"You: {short(text)}")
        try:
            print(f"  agent> {short(agent.send(text).text)!r}")
        except ModelError as exc:
            print(f"  FAILED: {short(str(exc), 150)}")
        print(f"  history: {len(agent.history)} messages, {characters(agent.history):,} characters")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how the context grows.")
    parser.add_argument("--repeats", type=int, default=3, help="runs (default 3)")
    parser.add_argument("--lines", type=int, default=30, help="lines per file (default 30)")
    parser.add_argument("--model", default=os.environ.get("GROQ_MODEL", DEFAULT_MODEL))
    parser.add_argument("--stuck", action="store_true", help="one agent, two turns, no suite")
    parser.add_argument("--keep", type=int, help="full tool results only for the newest N steps")
    parser.add_argument("--cap", type=int, help="cut any tool result to N characters")
    parser.add_argument("--notes", action="store_true", help="ask the model to note findings")
    parser.add_argument("--search", action="store_true", help="offer search_files; open task")
    parser.add_argument("--latency", action="store_true", help="each day's highest latency")
    parser.add_argument("--compact", type=int, help="summarise above N input tokens")
    args = parser.parse_args()

    try:
        view = make_view(args.keep, args.cap)
        compaction = None if args.compact is None else Compaction(args.compact)
    except ValueError as exc:
        parser.error(str(exc))

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set.")
    provider = GroqProvider(api_key=api_key, model=args.model)
    files = reports(args.lines)
    size = sum(len(content) for content in files.values())
    print(f"{DAYS} files of {args.lines} lines, {size:,} characters in all")
    print(f"view: results of {args.keep or 'all'} newest steps, cap {args.cap or 'none'}")
    print(f"notes: {'asked for' if args.notes else 'no'}")
    print(f"search: {'offered' if args.search else 'no'}")
    print(f"compaction: {'no' if compaction is None else f'above {args.compact:,} tokens'}\n")
    highest = highest_latencies(files)
    if args.latency:
        task = latency_task(files)
    else:
        task = SEARCH_TASK if args.search else TASK

    with TemporaryDirectory(prefix="context-evals-") as base:

        def make_agent() -> Agent:
            workspace = Workspace(Path(mkdtemp(dir=base)), files)
            tools = [t for t in workspace.tools() if t.spec.name in ("list_files", "read_file")]
            if args.search:
                tools.append(workspace.search_tool())
            return Agent(
                provider,
                system_prompt=system_prompt(args.notes),
                tools=tools,
                max_steps=15,
                retry=RetryPolicy(max_attempts=6, max_delay=60.0),  # free tier: 8,000 TPM
                view=view,
                compaction=compaction,
            )

        if args.stuck:
            show_stuck_session(make_agent(), task)
            return
        runs: list[RunResult] = []
        try:
            for number, run in enumerate(run_suite([task], make_agent, args.repeats), 1):
                print_run(number, run)
                sizes = inputs_per_call(run.events)
                print(f"      in per call: {' → '.join(f'{n:,}' for n in sizes)}")
                for i, summary in enumerate(summaries(run.events), 1):
                    line = f"      summary {i}: {len(summary):,} chars"
                    if args.latency:
                        kept = kept_latencies(summary, highest)
                        line += f", highest kept for days {kept}"
                    print(line)
                if run.outcome != "pass":  # the record, folded from the log, even after an error
                    for line in trajectory(fold(run.events).history):
                        print(f"        {line}")
                if run.outcome == "fail" and run.result is not None:  # the answer, uncut
                    for line in run.result.text.splitlines():
                        print(f"        | {line}")
                if run.error is not None:
                    print(f"      {run.error}")
                runs.append(run)
        except KeyboardInterrupt:
            print("\nInterrupted: the summary covers the runs that finished.")
    print_summary(summarize(runs))


if __name__ == "__main__":
    main()
