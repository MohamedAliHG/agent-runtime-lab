"""Agent trajectory contract: every send() leaves a complete, ordered record.

History answers "what will the model see next?"; the event log answers "what
happened?". They agree on everything that was committed, and the log
additionally records what history deliberately leaves out: failed calls,
interrupted tools, per-call usage and turn boundaries.
"""

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.event_log import EventLog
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
from agentruntimelab.state import fold
from agentruntimelab.tools import Tool, ToolSpec


def reply(text: str, input_tokens: int = 1, output_tokens: int = 1) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(input_tokens, output_tokens), "end_turn")


def calls(*tool_calls: ToolCall, input_tokens: int = 1, output_tokens: int = 1) -> ModelResponse:
    return ModelResponse(
        AssistantMessage(tool_calls=tool_calls), Usage(input_tokens, output_tokens), "tool_use"
    )


def multiply_call(call_id: str, a: float, b: float) -> ToolCall:
    return ToolCall(id=call_id, name="multiply", arguments={"a": a, "b": b})


def make_multiply(executions: list[tuple[float, float]] | None = None) -> Tool:
    def multiply(a: float, b: float) -> str:
        if a == 0 and b == 0:
            raise KeyboardInterrupt  # stand-in for Ctrl-C arriving mid-tool
        if executions is not None:
            executions.append((a, b))
        return str(a * b)

    spec = ToolSpec(name="multiply", description="Multiply two numbers.", parameters={})
    return Tool(spec=spec, function=multiply)


def messages_in(events: tuple[Event, ...]) -> list[Message]:
    """Every message the log says was produced, in order."""
    found: list[Message] = []
    for event in events:
        match event:
            case TurnStarted(message=message):
                found.append(message)
            case ModelCallFinished(response=response):
                found.append(response.message)
            case ToolCallFinished(result=result):
                found.append(result)
    return found


def usage_in(events: tuple[Event, ...]) -> Usage:
    total = Usage()
    for event in events:
        if isinstance(event, ModelCallFinished):
            total += event.response.usage
    return total


# --- the shape of a turn ----------------------------------------------------------


def test_text_turn_records_start_one_model_call_and_finish() -> None:
    hi = reply("hi")
    agent = Agent(ScriptedModel([hi]))

    agent.send("hello")

    assert agent.log.events[1:] == (  # [0] is SessionStarted
        TurnStarted(UserMessage("hello")),
        ModelCallStarted(step=1),
        ModelCallFinished(step=1, response=hi),
        TurnFinished(stop_reason="end_turn", text="hi"),
    )


def test_tool_turn_records_every_call_and_execution_in_order() -> None:
    ask, answer = calls(multiply_call("c1", 2, 3)), reply("6")
    agent = Agent(ScriptedModel([ask, answer]), tools=[make_multiply()])

    agent.send("2x3?")

    assert agent.log.events[1:] == (
        TurnStarted(UserMessage("2x3?")),
        ModelCallStarted(step=1),
        ModelCallFinished(step=1, response=ask),
        ToolCallStarted(multiply_call("c1", 2, 3)),
        ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="6")),
        ModelCallStarted(step=2),
        ModelCallFinished(step=2, response=answer),
        TurnFinished(stop_reason="end_turn", text="6"),
    )


def test_each_parallel_tool_call_is_started_then_finished_before_the_next() -> None:
    model = ScriptedModel(
        [calls(multiply_call("c1", 2, 3), multiply_call("c2", 4, 5)), reply("ok")]
    )
    agent = Agent(model, tools=[make_multiply()])

    agent.send("2x3 and 4x5?")

    tool_events = [e for e in agent.log.events if isinstance(e, ToolCallStarted | ToolCallFinished)]
    assert tool_events == [
        ToolCallStarted(multiply_call("c1", 2, 3)),
        ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="6")),
        ToolCallStarted(multiply_call("c2", 4, 5)),
        ToolCallFinished(ToolResultMessage(call_id="c2", name="multiply", content="20")),
    ]


def test_tool_error_is_a_finished_call_not_a_failed_turn() -> None:
    """A tool error is an observation for the model; the turn goes on."""
    bad = ToolCall(id="c1", name="divide", arguments={})
    agent = Agent(ScriptedModel([calls(bad), reply("can't")]), tools=[make_multiply()])

    agent.send("1/0?")

    finished = [e for e in agent.log.events if isinstance(e, ToolCallFinished)]
    assert len(finished) == 1
    assert finished[0].result.is_error
    assert agent.log.events[-1] == TurnFinished(stop_reason="end_turn", text="can't")


def test_steps_are_numbered_from_one_within_each_turn() -> None:
    model = ScriptedModel([calls(multiply_call("c1", 1, 1)), reply("a"), reply("b")])
    agent = Agent(model, tools=[make_multiply()])

    agent.send("one")
    agent.send("two")

    steps = [e.step for e in agent.log.events if isinstance(e, ModelCallStarted)]
    assert steps == [1, 2, 1]


def test_max_steps_turn_finishes_with_max_steps_and_no_text() -> None:
    model = ScriptedModel([calls(multiply_call(f"c{i}", i, i)) for i in range(1, 4)])
    agent = Agent(model, tools=[make_multiply()], max_steps=2)

    agent.send("loop")

    assert agent.log.events[-1] == TurnFinished(stop_reason="max_steps", text="")
    assert sum(isinstance(e, ModelCallStarted) for e in agent.log.events) == 2


# --- failures: the log records what history leaves out ----------------------------


def test_failed_first_call_is_recorded_although_history_is_unchanged() -> None:
    agent = Agent(ScriptedModel([ModelError("down", status_code=503)]))

    with pytest.raises(ModelError):
        agent.send("hello")

    assert agent.history == ()  # all-or-nothing: nothing happened in the world...
    assert agent.log.events[1:] == (  # ...but the attempt did happen
        TurnStarted(UserMessage("hello")),
        ModelCallStarted(step=1),
        ModelCallFailed(step=1, error_type="ModelError", message="down", status_code=503),
        TurnFailed(error_type="ModelError", message="down"),
    )


def test_failure_mid_loop_records_the_completed_step_and_the_failed_one() -> None:
    ask = calls(multiply_call("c1", 2, 3))
    agent = Agent(
        ScriptedModel([ask, ModelError("down", status_code=503)]), tools=[make_multiply()]
    )

    with pytest.raises(ModelError):
        agent.send("2x3?")

    assert agent.log.events[3:] == (
        ModelCallFinished(step=1, response=ask),
        ToolCallStarted(multiply_call("c1", 2, 3)),
        ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="6")),
        ModelCallStarted(step=2),
        ModelCallFailed(step=2, error_type="ModelError", message="down", status_code=503),
        TurnFailed(error_type="ModelError", message="down"),
    )


def test_unexpected_exception_from_the_model_is_recorded_without_status() -> None:
    agent = Agent(ScriptedModel([]))  # exhausted: raises RuntimeError, not ModelError

    with pytest.raises(RuntimeError):
        agent.send("hello")

    failed = agent.log.events[3]
    assert isinstance(failed, ModelCallFailed)
    assert failed.status_code is None
    assert failed.error_type == "RuntimeError"
    assert "no more responses" in failed.message
    assert isinstance(agent.log.events[-1], TurnFailed)


def test_interrupt_inside_a_tool_leaves_a_started_call_with_no_finish() -> None:
    """The ambiguous case made visible: c2 began, and nobody knows how far it got.

    It also exposes the per-step commit hole: c1 really ran, yet history doesn't
    show it, because its step never completed. Only the log knows.
    """
    executions: list[tuple[float, float]] = []
    model = ScriptedModel([calls(multiply_call("c1", 2, 3), multiply_call("c2", 0, 0))])
    agent = Agent(model, tools=[make_multiply(executions)])

    with pytest.raises(KeyboardInterrupt):
        agent.send("go")

    assert executions == [(2, 3)]
    assert agent.history == ()
    assert agent.log.events[-3:] == (
        ToolCallFinished(ToolResultMessage(call_id="c1", name="multiply", content="6")),
        ToolCallStarted(multiply_call("c2", 0, 0)),
        TurnFailed(error_type="KeyboardInterrupt", message=""),
    )


# --- the log and the agent's state agree ------------------------------------------


def test_log_messages_match_history_for_committed_turns() -> None:
    """History is (for now) a projection of the log; M4 will build it that way."""
    model = ScriptedModel(
        [
            reply("hi"),
            calls(multiply_call("c1", 2, 3)),
            reply("6"),
            calls(multiply_call("c2", 4, 5)),
            ModelError("down", status_code=503),  # fails after a committed step
        ]
    )
    agent = Agent(model, tools=[make_multiply()])
    agent.send("hello")
    agent.send("2x3?")
    with pytest.raises(ModelError):
        agent.send("4x5?")

    assert messages_in(agent.log.events) == list(agent.history)


def test_logged_usage_matches_total_usage_including_failed_turns() -> None:
    model = ScriptedModel(
        [
            reply("hi", 10, 2),
            calls(multiply_call("c1", 2, 3), input_tokens=20, output_tokens=3),
            ModelError("down", status_code=503),
        ]
    )
    agent = Agent(model, tools=[make_multiply()])
    agent.send("hello")
    with pytest.raises(ModelError):
        agent.send("2x3?")

    assert usage_in(agent.log.events) == agent.total_usage == Usage(30, 5)


# --- the log itself ----------------------------------------------------------------


def test_one_log_spans_all_turns_with_contiguous_sequence_numbers() -> None:
    agent = Agent(ScriptedModel([reply("a"), reply("b")]))

    agent.send("one")
    agent.send("two")

    assert [entry.seq for entry in agent.log.entries] == list(range(1, 10))


def test_agent_records_into_a_provided_log() -> None:
    log = EventLog()
    agent = Agent(ScriptedModel([reply("hi")]), log=log)

    agent.send("hello")

    assert agent.log is log
    assert len(log.entries) == 5


def test_a_new_agent_records_its_configuration_first() -> None:
    agent = Agent(
        ScriptedModel([]), system_prompt="Be brief.", tools=[make_multiply()], max_steps=3
    )

    assert agent.log.events == (
        SessionStarted(system_prompt="Be brief.", tool_names=("multiply",), max_steps=3),
    )


def test_an_agent_refuses_a_log_that_already_has_events() -> None:
    """Until restore exists (B3), adopting old events would make the log lie."""
    log = EventLog()
    Agent(ScriptedModel([]), log=log)

    with pytest.raises(ValueError):
        Agent(ScriptedModel([]), log=log)

    assert len(log.entries) == 1


def test_agents_get_separate_logs_by_default() -> None:
    model = ScriptedModel([reply("for A"), reply("for B")])
    a, b = Agent(model), Agent(model)

    a.send("hello")

    assert len(a.log.entries) == 5
    assert len(b.log.entries) == 1  # only its SessionStarted


# --- the agent's state is the fold of its log ---------------------------------------


def run_text(agent: Agent) -> None:
    agent.send("hello")


def run_tools_then_text(agent: Agent) -> None:
    agent.send("2x3?")


def run_into_max_steps(agent: Agent) -> None:
    agent.send("loop")


def run_into_model_error_after_a_step(agent: Agent) -> None:
    with pytest.raises(ModelError):
        agent.send("2x3?")


def run_into_interrupt_mid_step(agent: Agent) -> None:
    with pytest.raises(KeyboardInterrupt):
        agent.send("go")


SCENARIOS = [
    ([reply("hi")], run_text),
    ([calls(multiply_call("c1", 2, 3)), reply("6")], run_tools_then_text),
    ([calls(multiply_call(f"c{i}", i, i)) for i in range(1, 4)], run_into_max_steps),
    (
        [calls(multiply_call("c1", 2, 3)), ModelError("down", status_code=503)],
        run_into_model_error_after_a_step,
    ),
    (
        [calls(multiply_call("c1", 2, 3), multiply_call("c2", 0, 0))],
        run_into_interrupt_mid_step,
    ),
]


@pytest.mark.parametrize(
    ("script", "run"), SCENARIOS, ids=["text", "tools", "max-steps", "model-error", "interrupt"]
)
def test_history_and_usage_are_the_fold_of_the_log(
    script: list[ModelResponse | Exception], run: Callable[[Agent], None]
) -> None:
    """What makes restore possible: folding the log rebuilds the agent's state exactly."""
    agent = Agent(ScriptedModel([reply("ok"), *script]), tools=[make_multiply()], max_steps=2)
    agent.send("first")  # a committed turn before the scenario
    run(agent)

    state = fold(agent.log.events)
    assert state.history == agent.history
    assert state.usage == agent.total_usage
    assert not state.in_turn


def test_an_impossible_event_is_refused_before_it_is_written() -> None:
    """Validate, then persist: the log never holds an event the state rejected."""
    agent = Agent(ScriptedModel([]))

    with pytest.raises(ValueError):
        agent._record(TurnFinished(stop_reason="end_turn", text=""))  # no turn is open

    assert len(agent.log.entries) == 1


def test_an_event_that_fails_to_persist_does_not_change_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persist, then publish: if TurnStarted can't be written, no turn is open."""
    real_fsync = os.fsync

    def broken_fsync(fd: int) -> None:
        raise OSError("disk full")

    with EventLog.open(tmp_path / "session.jsonl") as log:
        agent = Agent(ScriptedModel([reply("hi")]), log=log)
        monkeypatch.setattr(os, "fsync", broken_fsync)
        with pytest.raises(OSError):
            agent.send("hello")
        monkeypatch.setattr(os, "fsync", real_fsync)

        assert agent.send("hello").text == "hi"  # not "a turn is already open"
