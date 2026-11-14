"""Restore contract: an agent built on a log that already has events continues it.

    Agent(model, ..., log=EventLog.open(path))

- Its state is the fold of the log: same history, same usage, and the model's
  next call sees the old conversation.
- It must be configured as the log says (SessionStarted): a different system
  prompt, tool set or max_steps is refused, and nothing is written.
- A turn the previous process never finished (killed mid-turn) is closed with
  TurnFailed("Abandoned"); its open step is dropped, its completed steps stay.
- A log whose events make no sense as a sequence is refused.
"""

from pathlib import Path

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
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
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ScriptedModel
from agentruntimelab.tools import Tool, ToolSpec

PROMPT = "Be brief."


def multiply_tool() -> Tool:
    def multiply(a: float, b: float) -> str:
        return str(a * b)

    spec = ToolSpec(name="multiply", description="Multiply two numbers.", parameters={})
    return Tool(spec=spec, function=multiply)


ONE_EACH = Usage(1, 1)


def reply(text: str, usage: Usage = ONE_EACH) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), usage, "end_turn")


def asks(*tool_calls: ToolCall) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=tool_calls), Usage(2, 2), "tool_use")


def call(call_id: str, a: float, b: float) -> ToolCall:
    return ToolCall(id=call_id, name="multiply", arguments={"a": a, "b": b})


def agent_on(path: Path, *script: ModelResponse | Exception) -> tuple[Agent, ScriptedModel]:
    """An agent with the standard configuration, on the log file at path."""
    model = ScriptedModel(script)
    log = EventLog.open(path)
    return Agent(model, system_prompt=PROMPT, tools=[multiply_tool()], log=log), model


def write_log(path: Path, events: list[Event]) -> None:
    """What a process leaves behind if it is killed right after the last event."""
    with EventLog.open(path) as log:
        for event in events:
            log.append(event)


SESSION = SessionStarted(system_prompt=PROMPT, tool_names=("multiply",), max_steps=10)


# --- continuing a session ----------------------------------------------------------


def test_a_restored_agent_has_the_same_history_and_usage(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    first, _ = agent_on(path, reply("hi", Usage(5, 1)), asks(call("c1", 2, 3)), reply("6"))
    first.send("hello")
    first.send("2x3?")
    first.log.close()

    restored, _ = agent_on(path)

    assert restored.history == first.history
    assert restored.total_usage == first.total_usage
    restored.log.close()


def test_restoring_a_finished_session_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    first, _ = agent_on(path, reply("hi"))
    first.send("hello")
    first.log.close()
    before = path.read_bytes()

    restored, _ = agent_on(path)
    restored.log.close()

    assert path.read_bytes() == before  # no second SessionStarted, nothing closed


def test_the_model_sees_the_restored_conversation(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    first, _ = agent_on(path, reply("hi"))
    first.send("hello")
    first.log.close()

    restored, model = agent_on(path, reply("still here"))
    restored.send("are you there?")
    restored.log.close()

    assert model.requests[0].messages == (
        UserMessage("hello"),
        AssistantMessage("hi"),
        UserMessage("are you there?"),
    )


def test_the_restored_session_keeps_growing_one_log(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    first, _ = agent_on(path, reply("hi"))
    first.send("hello")
    first.log.close()

    restored, _ = agent_on(path, reply("again"))
    restored.send("hello again")
    restored.log.close()

    with EventLog.open(path) as log:
        assert [e.seq for e in log.entries] == list(range(1, 10))
        assert sum(isinstance(e, SessionStarted) for e in log.events) == 1


# --- configuration -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("system_prompt", "tools", "max_steps"),
    [
        ("Be verbose.", True, 10),
        (None, True, 10),
        (PROMPT, False, 10),
        (PROMPT, True, 3),
    ],
    ids=["other-prompt", "no-prompt", "other-tools", "other-max-steps"],
)
def test_a_different_configuration_is_refused_and_nothing_is_written(
    tmp_path: Path, system_prompt: str | None, tools: bool, max_steps: int
) -> None:
    """History was produced under the logged configuration; continuing under another
    would leave a log that no single configuration explains."""
    path = tmp_path / "session.jsonl"
    first, _ = agent_on(path, reply("hi"))
    first.send("hello")
    first.log.close()
    before = path.read_bytes()

    with EventLog.open(path) as log, pytest.raises(ValueError):
        Agent(
            ScriptedModel([]),
            system_prompt=system_prompt,
            tools=[multiply_tool()] if tools else [],
            max_steps=max_steps,
            log=log,
        )

    assert path.read_bytes() == before


def test_a_refused_agent_does_not_close_an_abandoned_turn(tmp_path: Path) -> None:
    """Check first, then write: a misconfigured agent must leave the session as it was."""
    path = tmp_path / "session.jsonl"
    write_log(path, [SESSION, TurnStarted(UserMessage("lost")), ModelCallStarted(step=1)])
    before = path.read_bytes()

    with EventLog.open(path) as log, pytest.raises(ValueError):
        Agent(ScriptedModel([]), system_prompt="Be verbose.", tools=[multiply_tool()], log=log)

    assert path.read_bytes() == before


# --- a session whose process died mid-turn -----------------------------------------


def test_an_abandoned_turn_is_closed_when_the_session_is_restored(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(
        path,
        [
            SESSION,
            TurnStarted(UserMessage("2x3?")),
            ModelCallStarted(step=1),
            ModelCallFinished(step=1, response=asks(call("c1", 2, 3))),
            ToolCallStarted(call("c1", 2, 3)),  # killed while the tool ran
        ],
    )

    restored, _ = agent_on(path)
    restored.log.close()

    assert restored.log.events[-1] == TurnFailed(
        error_type="Abandoned", message="the process ended before the turn finished"
    )
    assert restored.history == ()  # the open step is dropped, as for any failed turn
    assert restored.total_usage == Usage(2, 2)  # but its tokens were spent


def test_an_abandoned_turn_keeps_its_completed_steps(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    step_one = asks(call("c1", 2, 3))
    result = ToolResultMessage(call_id="c1", name="multiply", content="6")
    write_log(
        path,
        [
            SESSION,
            TurnStarted(UserMessage("2x3, then 4x5?")),
            ModelCallStarted(step=1),
            ModelCallFinished(step=1, response=step_one),
            ToolCallStarted(call("c1", 2, 3)),
            ToolCallFinished(result),  # step 1 complete
            ModelCallStarted(step=2),  # killed while waiting for the model
        ],
    )

    restored, _ = agent_on(path)
    restored.log.close()

    assert restored.history == (UserMessage("2x3, then 4x5?"), step_one.message, result)


def test_after_closing_an_abandoned_turn_the_agent_takes_new_turns(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, [SESSION, TurnStarted(UserMessage("lost")), ModelCallStarted(step=1)])

    restored, model = agent_on(path, reply("hi"))
    result = restored.send("hello")
    restored.log.close()

    assert result.text == "hi"
    assert model.requests[0].messages == (UserMessage("hello"),)
    with EventLog.open(path) as log:
        assert isinstance(log.events[3], TurnFailed)
        assert log.events[-1] == TurnFinished(stop_reason="end_turn", text="hi")


# --- logs that can't be continued --------------------------------------------------


@pytest.mark.parametrize(
    "events",
    [
        [TurnStarted(UserMessage("hello"))],  # no SessionStarted: not an agent's log
        [SESSION, TurnFinished(stop_reason="end_turn", text="hi")],  # finished, never started
    ],
    ids=["no-session", "impossible-sequence"],
)
def test_a_log_that_makes_no_sense_is_refused(tmp_path: Path, events: list[Event]) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, events)
    before = path.read_bytes()

    with EventLog.open(path) as log, pytest.raises(ValueError):
        Agent(ScriptedModel([]), system_prompt=PROMPT, tools=[multiply_tool()], log=log)

    assert path.read_bytes() == before
