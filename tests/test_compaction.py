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
from agentruntimelab.context import (
    SUMMARY_INTRO,
    SUMMARY_PROMPT,
    SUMMARY_SYSTEM,
    Compaction,
    cap_results,
    compacted,
    summary_request,
    transcript,
)
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
    CompactionFailed,
    CompactionStarted,
    ContextCompacted,
    Event,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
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


# --- commit 2: the agent compacts ------------------------------------------------------------
#
#   Agent(..., compaction=Compaction(threshold, keep))
#   Compaction.due(state) -> through | None    # pure: the last request's measured size
#
# - It compacts before a model call once the last request measured more than
#   `threshold` input tokens, summarising everything before the newest `keep` steps.
# - A compaction resets the measurement: no second compaction on a stale size.
# - The summary call is one user message (instructions + a plain-text transcript),
#   with no tools: any provider accepts it, and the model can't call a tool instead.
# - A failed or empty summary is recorded (CompactionFailed) and retried by the same
#   RetryPolicy; when retries run out, the turn fails.


def sized(response: ModelResponse, input_tokens: int) -> ModelResponse:
    """The same response, as if its request had measured `input_tokens`."""
    return ModelResponse(response.message, Usage(input_tokens, 10), response.stop_reason)


def summary(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(300, 40), "end_turn")


def compaction_events(agent: Agent) -> list[Event]:
    kinds = CompactionStarted | ContextCompacted | CompactionFailed
    return [e for e in agent.log.events if isinstance(e, kinds)]


def last_input_tokens(events: list[Event]) -> int:
    return fold(events).last_input_tokens


def test_the_state_remembers_the_last_request_size_until_a_compaction() -> None:
    assert last_input_tokens(STEPS) == 100  # asks(2) measured 100
    assert last_input_tokens([*STEPS, *COMPACTION]) == 0
    assert last_input_tokens([*STEPS, *FINISHED]) == 100  # it outlives the turn


@pytest.mark.parametrize(("threshold", "keep"), [(0, 2), (100, 0)])
def test_a_compaction_needs_a_threshold_and_steps_to_keep(threshold: int, keep: int) -> None:
    with pytest.raises(ValueError):
        Compaction(threshold=threshold, keep=keep)


def test_it_is_due_above_the_threshold_with_steps_to_spare() -> None:
    state = fold(STEPS)  # 2 steps, last request 100 tokens

    assert Compaction(threshold=99, keep=1).due(state) == 3  # where step 2 begins
    assert Compaction(threshold=100, keep=1).due(state) is None  # not above it
    assert Compaction(threshold=99, keep=2).due(state) is None  # nothing older to summarise


def test_it_is_not_due_again_before_a_new_measurement() -> None:
    assert Compaction(threshold=50, keep=1).due(fold([*STEPS, *COMPACTION])) is None


def test_it_is_not_due_where_the_summary_already_reaches() -> None:
    state = fold([*STEPS, *COMPACTION, *step(3)])  # summary through 3; steps begin 3 and 5

    assert Compaction(threshold=50, keep=1).due(state) == 5
    assert Compaction(threshold=50, keep=2).due(state) is None  # 3 is already summarised


def test_the_summary_request_is_a_transcript_in_one_message() -> None:
    state = fold([*STEPS, *COMPACTION, *step(3)])

    [request] = summary_request(state, 5)

    assert isinstance(request, UserMessage)
    text = request.content
    assert text.startswith(SUMMARY_PROMPT)
    assert SUMMARY in text  # the earlier summary is carried forward
    assert "read(day=2)" in text and content(2) in text  # what the new summary adds
    assert content(1) not in text and content(3) not in text  # already summarised / kept


def test_transcript_shows_who_said_what() -> None:
    error = ToolResultMessage(call_id="r2", content="no such day", name="read", is_error=True)
    messages: list[Message] = [TASK, asks(1).message, result_of(1), AssistantMessage("Hmm."), error]

    assert transcript(messages).splitlines() == [
        "[user] Which day had the error?",
        "[assistant calls] read(day=1)",
        f"[read result] {content(1)}",
        "[assistant] Hmm.",
        "[read error] no such day",
    ]


def result_of(n: int) -> ToolResultMessage:
    return ToolResultMessage(call_id=f"r{n}", content=content(n), name="read")


def live(
    script: list[ModelResponse | Exception], compaction: Compaction
) -> tuple[Agent, ScriptedModel]:
    model = ScriptedModel(script)
    agent = Agent(model, tools=TOOLS, compaction=compaction, sleep=lambda seconds: None)
    return agent, model


BIG = 9_000  # what a request measures once it is too large


def test_the_agent_compacts_before_the_call_that_would_be_too_big() -> None:
    agent, model = live(
        [sized(asks(1), 500), sized(asks(2), BIG), summary("Day 1: no error."), reply("day 2")],
        Compaction(threshold=5_000, keep=1),
    )

    agent.send(TASK.content)

    assert compaction_events(agent) == [
        CompactionStarted(3),
        ContextCompacted(3, "Day 1: no error.", Usage(300, 40)),
    ]
    summary_call, after = model.requests[2], model.requests[3]
    assert summary_call.system == SUMMARY_SYSTEM and summary_call.tools == ()
    assert after.messages[0] == UserMessage(f"{SUMMARY_INTRO}\nDay 1: no error.")
    assert after.messages[1] == TASK
    assert content(1) not in [m.content for m in after.messages]
    assert agent.history == fold(agent.log.events).history  # the record stays whole


def test_without_compaction_nothing_is_summarised_however_large() -> None:
    model = ScriptedModel([sized(asks(1), BIG), sized(asks(2), BIG), reply("day 2")])
    agent = Agent(model, tools=TOOLS)

    agent.send(TASK.content)

    assert compaction_events(agent) == []


def test_a_failed_summary_is_recorded_and_retried() -> None:
    down = ModelError("busy", status_code=503, retryable=True)
    agent, _ = live(
        [sized(asks(1), 500), sized(asks(2), BIG), down, summary("Day 1: fine."), reply("day 2")],
        Compaction(threshold=5_000, keep=1),
    )

    agent.send(TASK.content)

    assert compaction_events(agent) == [
        CompactionStarted(3),
        CompactionFailed(3, "ModelError", "busy", 503, True, None),
        CompactionStarted(3),
        ContextCompacted(3, "Day 1: fine.", Usage(300, 40)),
    ]


def test_an_empty_summary_is_a_failure_not_a_summary() -> None:
    """gpt-oss sometimes answers with empty text: that must never erase history."""
    agent, _ = live(
        [
            sized(asks(1), 500),
            sized(asks(2), BIG),
            summary("  "),
            summary("Day 1: fine."),
            reply("ok"),
        ],
        Compaction(threshold=5_000, keep=1),
    )

    agent.send(TASK.content)

    kinds = [type(e).__name__ for e in compaction_events(agent)]
    assert kinds == [
        "CompactionStarted",
        "CompactionFailed",
        "CompactionStarted",
        "ContextCompacted",
    ]
    assert fold(agent.log.events).summary == "Day 1: fine."


def test_when_retries_run_out_the_turn_fails() -> None:
    refused = ModelError("bad request", status_code=400)
    agent, _ = live(
        [sized(asks(1), 500), sized(asks(2), BIG), refused],
        Compaction(threshold=5_000, keep=1),
    )

    with pytest.raises(ModelError):
        agent.send(TASK.content)

    assert isinstance(agent.log.events[-1], TurnFailed)
    assert fold(agent.log.events).summary is None


def test_a_crash_during_the_summary_call_compacts_again_on_resume() -> None:
    events = [*STEPS, CompactionStarted(3)]  # last request measured 100
    model = ScriptedModel([summary("Day 1: fine."), reply("day 2")])
    agent = Agent(model, tools=TOOLS, log=log_of(events), compaction=Compaction(50, keep=1))

    agent.resume()

    assert fold(agent.log.events).summary == "Day 1: fine."
    assert model.requests[0].system == SUMMARY_SYSTEM
