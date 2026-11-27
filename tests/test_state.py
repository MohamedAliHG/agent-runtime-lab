"""State contract: the agent's state is a fold over its events.

    state = apply(apply(apply(AgentState(), e1), e2), e3) ...  ==  fold(events)

apply is pure: same state and event in, same state out, nothing else touched.
It is also a state machine: an event that can't happen in the current state
(a turn inside a turn, a result nobody asked for) is refused with ValueError,
so a file that decodes line by line but makes no sense as a sequence is caught.

History follows the per-step commit rule from M2: a step's messages enter
history only once the step is complete — the reply has no tool calls, or the
last of its tool results has arrived. A turn that ends early drops its open step.

Inside a turn, the state holds everything the loop needs to continue it, so a
turn cut off by a crash can be continued by a new process that has none of the
old one's local variables: the turn's message, where it starts in history, its
usage, the model calls finished (its "program counter"), the answer once given,
the tool calls still to run, and the one running (if the process died there, its
outcome is unknown). Tool calls run one at a time, in the order requested.

A model call that started but never finished produced nothing, so the state is
as if it never started: continuing means calling the model for that same step.
"""

import pytest

from agentruntimelab.events import (
    Event,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnResumed,
    TurnStarted,
)
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    StopReason,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.state import AgentState, apply, fold

SESSION = SessionStarted(system_prompt=None, tool_names=("multiply",), max_steps=10)
HELLO = UserMessage("hello")
HI = AssistantMessage("hi")
C1 = ToolCall(id="c1", name="multiply", arguments={"a": 2, "b": 3})
C2 = ToolCall(id="c2", name="multiply", arguments={"a": 4, "b": 5})
ASK_BOTH = AssistantMessage(tool_calls=(C1, C2))
R1 = ToolResultMessage(call_id="c1", name="multiply", content="6")
R2 = ToolResultMessage(call_id="c2", name="multiply", content="20")


ONE_EACH = Usage(1, 1)


def finished(step: int, message: AssistantMessage, usage: Usage = ONE_EACH) -> ModelCallFinished:
    stop: StopReason = "tool_use" if message.tool_calls else "end_turn"
    return ModelCallFinished(step=step, response=ModelResponse(message, usage, stop))


# --- the empty state and the session ------------------------------------------------


def test_the_initial_state_is_empty() -> None:
    state = AgentState()

    assert state.config is None
    assert state.history == ()
    assert state.usage == Usage()
    assert not state.in_turn
    assert state.turn is None
    assert state.turn_start == 0
    assert state.turn_usage == Usage()
    assert state.step == 0
    assert state.answer is None
    assert state.calls_left == ()
    assert state.running is None


def test_session_started_stores_the_configuration() -> None:
    assert fold([SESSION]).config == SESSION


# --- history: the per-step commit rule ----------------------------------------------


def test_a_reply_without_tool_calls_commits_the_user_message_and_the_reply() -> None:
    state = fold([SESSION, TurnStarted(HELLO), ModelCallStarted(1), finished(1, HI)])

    assert state.history == (HELLO, HI)


def test_a_started_turn_is_not_in_history_yet() -> None:
    state = fold([SESSION, TurnStarted(HELLO), ModelCallStarted(1)])

    assert state.history == ()
    assert state.in_turn


def test_a_tool_step_is_committed_only_when_its_last_result_arrives() -> None:
    events: list[Event] = [
        SESSION,
        TurnStarted(HELLO),
        ModelCallStarted(1),
        finished(1, ASK_BOTH),
        ToolCallStarted(C1),
        ToolCallFinished(R1),
    ]

    assert fold(events).history == ()  # c2 hasn't run: the step is incomplete

    events += [ToolCallStarted(C2), ToolCallFinished(R2)]

    assert fold(events).history == (HELLO, ASK_BOTH, R1, R2)


def test_the_model_sees_history_plus_the_open_step() -> None:
    """What the next model call is sent, mid-turn: committed history + pending."""
    state = fold([SESSION, TurnStarted(HELLO), ModelCallStarted(1), finished(1, ASK_BOTH)])

    assert state.history == ()
    assert state.pending == (HELLO, ASK_BOTH)


def test_a_failed_turn_drops_its_open_step_but_keeps_completed_ones() -> None:
    state = fold(
        [
            SESSION,
            TurnStarted(HELLO),
            ModelCallStarted(1),
            finished(1, AssistantMessage(tool_calls=(C1,))),
            ToolCallStarted(C1),
            ToolCallFinished(R1),  # step 1 complete: committed
            ModelCallStarted(2),
            finished(2, AssistantMessage(tool_calls=(C2,))),
            ToolCallStarted(C2),  # interrupted here: step 2 never completes
            TurnFailed(error_type="KeyboardInterrupt", message=""),
        ]
    )

    assert state.history == (HELLO, AssistantMessage(tool_calls=(C1,)), R1)
    assert state.pending == ()
    assert not state.in_turn


def test_turns_accumulate_in_history() -> None:
    state = fold(
        [
            SESSION,
            TurnStarted(HELLO),
            ModelCallStarted(1),
            finished(1, HI),
            TurnFinished(stop_reason="end_turn", text="hi"),
            TurnStarted(UserMessage("again")),
            ModelCallStarted(1),
            finished(1, AssistantMessage("hi again")),
            TurnFinished(stop_reason="end_turn", text="hi again"),
        ]
    )

    assert state.history == (HELLO, HI, UserMessage("again"), AssistantMessage("hi again"))


# --- usage --------------------------------------------------------------------------


def test_usage_counts_every_finished_model_call_even_in_failed_turns() -> None:
    """The tokens were spent (and billed) whether or not the turn succeeded."""
    state = fold(
        [
            SESSION,
            TurnStarted(HELLO),
            ModelCallStarted(1),
            finished(1, AssistantMessage(tool_calls=(C1,)), Usage(10, 2)),
            ToolCallStarted(C1),
            ToolCallFinished(R1),
            ModelCallStarted(2),
            ModelCallFailed(step=2, error_type="ModelError", message="down", status_code=503),
            TurnFailed(error_type="ModelError", message="down"),
        ]
    )

    assert state.usage == Usage(10, 2)


# --- where a turn is: what continuing it needs to know ------------------------------

ASKED: list[Event] = [SESSION, TurnStarted(HELLO), ModelCallStarted(1), finished(1, ASK_BOTH)]
RAN_C2: list[Event] = [ToolCallStarted(C2), ToolCallFinished(R2)]


@pytest.mark.parametrize(
    ("events", "step", "calls_left", "running"),
    [
        ([SESSION, TurnStarted(HELLO)], 0, (), None),  # the model not called yet
        ([SESSION, TurnStarted(HELLO), ModelCallStarted(1)], 0, (), None),  # nothing back yet
        (ASKED, 1, (C1, C2), None),  # tools requested, none started
        ([*ASKED, ToolCallStarted(C1)], 1, (C1, C2), C1),  # c1 running: outcome unknown
        ([*ASKED, ToolCallStarted(C1), ToolCallFinished(R1)], 1, (C2,), None),  # c2 next
        (
            [*ASKED, ToolCallStarted(C1), ToolCallFinished(R1), ToolCallStarted(C2)],
            1,
            (C2,),
            C2,
        ),
        (
            [*ASKED, ToolCallStarted(C1), ToolCallFinished(R1)]
            + [ToolCallStarted(C2), ToolCallFinished(R2), ModelCallStarted(2)],
            1,
            (),
            None,
        ),  # step 1 complete, waiting for the model again: step 2 hasn't produced anything
    ],
    ids=[
        "turn-started",
        "model-call-started",
        "tools-requested",
        "first-tool-running",
        "first-tool-done",
        "second-tool-running",
        "second-model-call",
    ],
)
def test_the_state_says_where_the_turn_is(
    events: list[Event], step: int, calls_left: tuple[ToolCall, ...], running: ToolCall | None
) -> None:
    state = fold(events)

    assert state.in_turn
    assert state.step == step
    assert state.calls_left == calls_left
    assert state.running == running


def test_the_open_turn_knows_its_message_where_it_starts_and_its_own_usage() -> None:
    """What the loop kept in local variables (turn_start, turn_usage) must be state:
    a new process continuing the turn has no locals."""
    again = UserMessage("again")
    state = fold(
        [
            SESSION,
            TurnStarted(HELLO),
            ModelCallStarted(1),
            finished(1, HI, Usage(5, 5)),
            TurnFinished(stop_reason="end_turn", text="hi"),
            TurnStarted(again),
            ModelCallStarted(1),
            finished(1, ASK_BOTH, Usage(2, 3)),
        ]
    )

    assert state.turn == again
    assert state.turn_start == 2  # after (HELLO, HI)
    assert state.turn_usage == Usage(2, 3)  # this turn only
    assert state.usage == Usage(7, 8)  # the whole session


def test_a_reply_without_tool_calls_is_the_turn_answer() -> None:
    response = ModelResponse(HI, ONE_EACH, "end_turn")
    state = fold(
        [
            SESSION,
            TurnStarted(HELLO),
            ModelCallStarted(1),
            finished(1, AssistantMessage(tool_calls=(C1,))),
            ToolCallStarted(C1),
            ToolCallFinished(R1),
            ModelCallStarted(2),
            ModelCallFinished(step=2, response=response),
        ]
    )

    assert state.answer == response
    assert state.step == 2
    assert state.in_turn  # answered, but not finished until TurnFinished is recorded


def test_a_tool_request_is_not_an_answer() -> None:
    assert fold(ASKED).answer is None


@pytest.mark.parametrize(
    "events",
    [
        [SESSION, TurnStarted(HELLO)],
        [*ASKED, ToolCallStarted(C1), ToolCallFinished(R1), *RAN_C2],
    ],
    ids=["first-step", "after-a-tool-step"],
)
def test_a_model_call_that_never_finished_is_as_if_it_never_started(
    events: list[Event],
) -> None:
    """It produced nothing, so continuing means calling the model for the same step."""
    step = fold(events).step + 1
    failed = ModelCallFailed(step=step, error_type="ModelError", message="down")

    assert fold([*events, ModelCallStarted(step)]) == fold(events)
    assert fold([*events, ModelCallStarted(step), failed]) == fold(events)


def test_a_resumed_turn_continues_with_the_same_state() -> None:
    """TurnResumed marks where a new process took over; it changes nothing."""
    before = fold([*ASKED, ToolCallStarted(C1)])

    assert apply(before, TurnResumed()) == before


@pytest.mark.parametrize(
    "ending",
    [
        [ToolCallStarted(C1), TurnFailed(error_type="Abandoned", message="")],
        [
            ToolCallStarted(C1),
            ToolCallFinished(R1),
            ToolCallStarted(C2),
            ToolCallFinished(R2),
            ModelCallStarted(2),
            finished(2, HI),
            TurnFinished(stop_reason="end_turn", text="hi"),
        ],
    ],
    ids=["failed-mid-tool", "finished-with-an-answer"],
)
def test_between_turns_only_the_session_survives(ending: list[Event]) -> None:
    """A turn's position means nothing once the turn is over, however it ended.

    What survives belongs to the session: config, history, usage, the summary and
    the last request's measured size (M8: the next turn's first request resends it).
    """
    state = fold([*ASKED, *ending])

    assert state == AgentState(
        config=SESSION,
        history=state.history,
        usage=state.usage,
        summary=state.summary,
        summarized=state.summarized,
        last_input_tokens=state.last_input_tokens,
    )
    assert not state.in_turn


def test_a_failed_model_call_changes_nothing() -> None:
    """A fact about one attempt; whether the turn goes on is the loop's decision."""
    before = fold([SESSION, TurnStarted(HELLO), ModelCallStarted(1)])
    failed = ModelCallFailed(step=1, error_type="ModelError", message="down", status_code=503)

    assert apply(before, failed) == before


def test_apply_returns_a_new_state_and_leaves_the_old_one_alone() -> None:
    before = fold([SESSION, TurnStarted(HELLO)])

    after = apply(before, finished(1, HI))

    assert before == fold([SESSION, TurnStarted(HELLO)])  # unchanged
    assert after.history == (HELLO, HI)


# --- impossible sequences are refused -----------------------------------------------

TURN = TurnStarted(HELLO)


@pytest.mark.parametrize(
    "events",
    [
        [TURN],
        [SESSION, SESSION],
        [SESSION, TURN, TURN],
        [SESSION, ModelCallStarted(1)],
        [SESSION, TurnFinished(stop_reason="end_turn", text="")],
        [SESSION, TurnFailed(error_type="ModelError", message="down")],
        [SESSION, TURN, ToolCallFinished(R1)],
        [SESSION, TURN, ToolCallStarted(C1)],
        [*ASKED, ToolCallFinished(R1)],
        [*ASKED, ToolCallStarted(C2)],
        [*ASKED, ToolCallStarted(C1), ToolCallStarted(C2)],
        [*ASKED, ToolCallStarted(C1), ToolCallFinished(R2)],
        [*ASKED, ToolCallStarted(C1), ToolCallFinished(R1), ToolCallFinished(R1)],
        [*ASKED, ModelCallStarted(2)],
        [*ASKED, finished(2, HI)],
        [SESSION, TurnResumed()],
        [SESSION, TURN, ModelCallStarted(2)],
        [SESSION, TURN, ModelCallStarted(1), finished(2, HI)],
        [SESSION, TURN, ModelCallFailed(step=3, error_type="ModelError", message="")],
        [SESSION, TURN, ModelCallStarted(1), finished(1, HI), ModelCallStarted(2)],
        [
            SESSION,
            TURN,
            ModelCallStarted(1),
            finished(1, AssistantMessage(tool_calls=(C1,))),
            ToolCallStarted(C1),
            ToolCallFinished(R1),
            ModelCallStarted(1),
        ],
    ],
    ids=[
        "turn-before-session",
        "second-session",
        "turn-inside-turn",
        "model-call-outside-turn",
        "turn-finished-outside-turn",
        "turn-failed-outside-turn",
        "result-nobody-asked-for",
        "tool-nobody-asked-for",
        "finished-without-starting",
        "started-out-of-order",
        "two-tools-at-once",
        "result-for-another-call",
        "same-result-twice",
        "model-call-with-tools-unfinished",
        "model-reply-with-tools-unfinished",
        "resumed-outside-a-turn",
        "model-call-skips-a-step",
        "reply-for-another-step",
        "failure-for-another-step",
        "model-call-after-the-answer",
        "model-call-repeats-a-finished-step",
    ],
)
def test_impossible_sequences_are_refused(events: list[Event]) -> None:
    with pytest.raises(ValueError):
        fold(events)
