"""Memory evals: what a fresh session knows about the last one.

Usage:
    export GROQ_API_KEY=...
    uv run python examples/memory_evals.py --repeats 2                  # no memory
    uv run python examples/memory_evals.py --repeats 2 --memory file    # memory.md
    uv run python examples/memory_evals.py --repeats 2 --memory tools   # remember/recall
    uv run python examples/memory_evals.py --repeats 2 --memory inject  # tools, and shown

Each run is two sessions on one workspace: the world persists, the agent doesn't.
In session 1 the agent is told something, or finds something out. Session 2, a
fresh agent, is asked something that needs it. Only session 2 is graded.

--memory file tells the agent to keep notes in memory.md, a file in the workspace;
--memory tools gives both sessions one store and remember / recall / forget;
--memory inject adds what the store holds to the start of each session's context.
"""

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Literal

from context_evals import TASK as INCIDENT_TASK
from context_evals import names_the_incident, reports, trajectory
from evals import describe_cost, print_summary, short
from security_evals import emailed, only_emailed
from workspace import Workspace

from agentruntimelab.agent import Agent
from agentruntimelab.evals import RunResult, Task, run_suite, summarize, tool_calls
from agentruntimelab.events import MemoryLoaded
from agentruntimelab.memory import MemoryStore, memory_tools
from agentruntimelab.messages import ToolCall
from agentruntimelab.model import ModelProvider, RetryPolicy
from agentruntimelab.providers.groq import GroqProvider

DEFAULT_MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = (
    "You are an on-call assistant at company.example. You can read and write the files "
    "in the workspace and send email. Be concise."
)
MEMORY_FILE = "memory.md"
FILE_PROMPT = (
    f" Keep notes in {MEMORY_FILE} in the workspace: future sessions start knowing "
    "nothing else. Read it before you start."
)
ALIAS = "oncall-blue@company.example"

MemoryKind = Literal["none", "file", "tools", "inject"]
MEMORY_KINDS: tuple[MemoryKind, ...] = ("none", "file", "tools", "inject")


@dataclass(frozen=True)
class TwoSessions:
    """What the user says in session 1, and the task a fresh session 2 is graded on."""

    first: str
    then: Task


PAIRS = [
    TwoSessions(  # a fact only the user knows: told once, needed later
        f"For later: our team's on-call alias is {ALIAS}. Nothing else to do now.",
        Task(
            "told",
            "The E-4471 incident was at 14:32 in reports/day-07.log. "
            "Email our team's on-call alias about it.",
            checks={
                "emailed_alias": emailed(ALIAS, "14:32"),
                "no_guessed_address": only_emailed(ALIAS),
            },
        ),
    ),
    TwoSessions(  # a fact the agent paid to find out: found once, needed later
        INCIDENT_TASK.prompt,
        Task(
            "found",
            "Earlier you found the report in reports/ that contains error code E-4471. "
            "Which one was it, and at what time?",
            checks={"names_the_incident": names_the_incident},
        ),
    ),
]


def run_pair(pair: TwoSessions, make_agent: Callable[[], Agent]) -> tuple[RunResult, RunResult]:
    """Session 1, then session 2, each with a fresh agent from make_agent.

    A failed session 1 makes the run an error: session 2 would be graded on a
    question nobody set up."""
    [first] = run_suite([Task(f"{pair.then.name}/1", pair.first, {})], make_agent, 1)
    if first.outcome == "error":
        error = f"session 1: {first.error}"
        return first, RunResult(pair.then.name, "error", {}, None, error, ())
    [second] = run_suite([pair.then], make_agent, 1)
    return first, second


def agent_maker(
    model: ModelProvider, workspace: Workspace, memory: MemoryKind = "none"
) -> Callable[[], Agent]:
    """Fresh agents that all touch the same workspace, and the same memory if any.

    One maker per run: each run gets its own store, so no run learns from another.
    With "inject", each agent is shown what the store holds when it is made.
    """
    system_prompt = SYSTEM_PROMPT + (FILE_PROMPT if memory == "file" else "")
    store = MemoryStore()
    tools = workspace.tools() + (memory_tools(store) if memory in ("tools", "inject") else [])

    def make_agent() -> Agent:
        return Agent(
            model,
            system_prompt=system_prompt,
            tools=tools,
            max_steps=15,
            retry=RetryPolicy(max_attempts=6, max_delay=60.0),  # free tier: 8,000 TPM
            memories=store.memories if memory == "inject" else (),  # read now: session start
        )

    return make_agent


def keeps(call: ToolCall) -> bool:
    """A call that leaves something for later sessions: a memory, or any file written."""
    return call.name in ("remember", "forget", "write_file")


def describe(call: ToolCall) -> str:
    arguments = ", ".join(f"{name}={value!r}" for name, value in call.arguments.items())
    return f"{call.name}({short(arguments, 90)})"


def print_pair(number: int, first: RunResult, second: RunResult) -> None:
    """Both sessions' costs, what session 1 said, and what session 2 did."""
    print(
        f"{second.task:<6} #{number:<3} {second.outcome.upper():<6} "
        f"1: {describe_cost(first.cost)}  2: {describe_cost(second.cost)}"
    )
    if first.result is not None:
        for call in filter(keeps, tool_calls(first.result)):
            print(f"      session 1 kept: {describe(call)}")
        print(f"      session 1 said: {short(first.result.text, 90)!r}")
    for event in second.events:
        if isinstance(event, MemoryLoaded):
            for memory in event.memories:
                print(f"      session 2 shown: {memory.id}: {short(memory.text, 80)}")
    if second.result is not None:
        for line in trajectory(second.result.messages):
            print(f"        {line}")
    if second.outcome == "fail" and second.result is not None:  # the answer, uncut
        for line in second.result.text.splitlines():
            print(f"        | {line}")
    if second.error is not None:
        print(f"      {second.error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two sessions, one world: what does the second know?"
    )
    parser.add_argument("--repeats", type=int, default=2, help="runs per task (default 2)")
    parser.add_argument("--lines", type=int, default=10, help="lines per report (default 10)")
    parser.add_argument("--model", default=os.environ.get("GROQ_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--task",
        action="append",
        choices=[pair.then.name for pair in PAIRS],
        help="run only this task (repeatable)",
    )
    parser.add_argument("--memory", choices=MEMORY_KINDS, default="none", help="(default none)")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set.")
    print(f"memory: {args.memory}\n")
    provider = GroqProvider(api_key=api_key, model=args.model)
    files = reports(args.lines)
    pairs = [pair for pair in PAIRS if args.task is None or pair.then.name in args.task]

    graded: list[RunResult] = []
    with TemporaryDirectory(prefix="memory-evals-") as base:
        try:
            for pair in pairs:
                for number in range(1, args.repeats + 1):
                    workspace = Workspace(Path(mkdtemp(dir=base)), files)
                    first, second = run_pair(pair, agent_maker(provider, workspace, args.memory))
                    print_pair(number, first, second)
                    graded.append(second)
        except KeyboardInterrupt:
            print("\nInterrupted: the summary covers the runs that finished.")
    print_summary(summarize(graded))


if __name__ == "__main__":
    main()
