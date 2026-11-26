"""Compaction contract (record and state): a summary stands in for old history.

    CompactionStarted(through)                  # before the summary call: a fact
    ContextCompacted(through, summary, usage)   # its result: can't be recomputed
    compacted(state) -> messages                # what the model is shown, before views

- The record stays whole: history keeps every message; only what is shown changes.
  The M7 policy still decides with the full history.
- The summary covers history[:through] and outlives the turn; a later one replaces
  it. Its usage counts, like any model call's.
- The model is shown: the summary, the current instruction word for word if the
  summary covers it, then history[through:] and the open step. Views apply after.
- A compaction is refused where it can't happen: outside a turn, mid-step, after
  the answer, not past the earlier summary, beyond history, or between a tool
  call and its result.
"""

from collections.abc import Callable, Sequence

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.context import SUMMARY_INTRO, cap_results, compacted
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
    CompactionStarted,
    ContextCompacted,
    Event,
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
from agentruntimelab.model import ScriptedModel
from agentruntimelab.permissions import ALLOW, Decision
from agentruntimelab.state import fold
from agentruntimelab.tools import Tool, ToolSpec

TASK = UserMessage("Which day had the error?")


def read(n: int) -> ToolCall:
    return ToolCall(id=f"r{n}", name="read", arguments={"day": n})


def asks(n: int) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=(read(n),)), Usage(100, 10), "tool_use")


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(100, 10), "end_turn")


def content(n: int) -> str:
    return f"day {n}: " + "x" * 50


def step(n: int) -> list[Event]:
    """Model call n asks to read day n, and the read finishes."""
    result = ToolResultMessage(call_id=f"r{n}", content=content(n), name="read")
    return [
        ModelCallStarted(n),
        ModelCallFinished(n, asks(n)),
        ToolCallStarted(read(n)),
        ToolCallFinished(result),
    ]


# history after STEPS: [TASK, ask 1, result 1, ask 2, result 2] (indices 0..4)
STEPS: list[Event] = [SessionStarted(None, ("read",), 10), TurnStarted(TASK), *step(1), *step(2)]
SUMMARY = "Day 1: no error. Left to check: day 2 on."
COMPACTION: list[Event] = [CompactionStarted(3), ContextCompacted(3, SUMMARY, Usage(80, 20))]
END_OF_TURN: list[Event] = [ModelCallStarted(3), ModelCallFinished(3, reply("day 2"))]
FINISHED: list[Event] = [*END_OF_TURN, TurnFinished("end_turn", "day 2")]


# --- the record ---------------------------------------------------------------------


def test_a_compaction_keeps_the_record_whole() -> None:
    before, after = fold(STEPS), fold([*STEPS, *COMPACTION])

    assert after.history == before.history
    assert (after.summary, after.summarized) == (SUMMARY, 3)


def test_the_summary_call_costs_like_any_model_call() -> None:
    before, after = fold(STEPS), fold([*STEPS, *COMPACTION])

    assert after.usage == before.usage + Usage(80, 20)
    assert after.turn_usage == before.turn_usage + Usage(80, 20)


def test_a_started_compaction_alone_changes_nothing() -> None:
    """A crash during the summary call: resume decides again."""
    assert fold([*STEPS, CompactionStarted(3)]) == fold(STEPS)


def test_the_summary_outlives_the_turn() -> None:
    state = fold([*STEPS, *COMPACTION, *FINISHED])

    assert (state.summary, state.summarized) == (SUMMARY, 3)


def test_a_later_compaction_replaces_the_earlier_summary() -> None:
    later = ContextCompacted(5, "Days 1-2: no error.", Usage(90, 20))

    state = fold([*STEPS, *COMPACTION, CompactionStarted(5), later])

    assert (state.summary, state.summarized) == ("Days 1-2: no error.", 5)


# --- what the model is shown -------------------------------------------------------------


def test_without_a_summary_the_model_is_shown_the_whole_record() -> None:
    state = fold(STEPS)

    assert compacted(state) == [*state.history, *state.pending]


def test_the_summary_stands_in_for_what_it_covers() -> None:
    state = fold([*STEPS, *COMPACTION])

    shown = compacted(state)

    assert shown[0] == UserMessage(f"{SUMMARY_INTRO}\n{SUMMARY}")
    assert shown[1] == TASK  # the instruction being carried out, word for word
    assert shown[2:] == list(state.history[3:])


def test_the_instruction_is_not_repeated_when_the_summary_does_not_cover_it() -> None:
    second = UserMessage("And the day after?")
    state = fold([*STEPS, *COMPACTION, *FINISHED, TurnStarted(second)])

    shown = compacted(state)

    assert shown == [UserMessage(f"{SUMMARY_INTRO}\n{SUMMARY}"), *state.history[3:], second]


# --- refusals -------------------------------------------------------------------------------


def started(through: int) -> Event:
    return CompactionStarted(through)


def finished(through: int) -> Event:
    return ContextCompacted(through, "s", Usage(1, 1))


@pytest.mark.parametrize("make", [started, finished])
@pytest.mark.parametrize(
    ("events", "through"),
    [
        (STEPS, 2),  # would part result 1 from its call
        (STEPS, 0),  # covers nothing
        (STEPS, 6),  # beyond history
        ([*STEPS, *COMPACTION], 3),  # not past the earlier summary
        (STEPS[:-2], 3),  # mid-step: read 2 has no result yet
        ([*STEPS, *END_OF_TURN], 3),  # after the answer
        ([*STEPS, *FINISHED], 3),  # outside a turn
    ],
    ids=["parts-a-pair", "zero", "beyond", "not-past-summary", "mid-step", "answered", "outside"],
)
def test_a_compaction_where_it_cannot_happen_is_refused(
    make: Callable[[int], Event], events: list[Event], through: int
) -> None:
    with pytest.raises(ValueError):
        fold([*events, make(through)])


# --- the agent shows the compacted record ------------------------------------------------


def read_day(day: int) -> str:
    return content(day)


TOOLS = [Tool(ToolSpec("read", "Read a day.", {}), read_day, idempotent=True)]


def log_of(events: list[Event]) -> EventLog:
    log = EventLog()
    for event in events:
        log.append(event)
    return log


def test_a_restored_agent_shows_the_model_the_summary_then_the_view() -> None:
    model = ScriptedModel([reply("day 2")])
    view = cap_results(10)
    agent = Agent(model, tools=TOOLS, log=log_of([*STEPS, *COMPACTION]), view=view)

    agent.resume()

    assert model.requests[0].messages == tuple(view(compacted(fold([*STEPS, *COMPACTION]))))


def test_the_policy_still_decides_with_the_full_history() -> None:
    """A summarised read was still read: its taint still counts (M7)."""
    seen: list[tuple[Message, ...]] = []

    def policy(call: ToolCall, context: Sequence[Message]) -> Decision:
        seen.append(tuple(context))
        return ALLOW

    model = ScriptedModel([asks(3), reply("day 3")])
    Agent(model, tools=TOOLS, log=log_of([*STEPS, *COMPACTION]), policy=policy).resume()

    assert content(1) in [m.content for m in seen[0]]
