"""Resume contract: a turn the previous process didn't finish can be continued.

    agent = Agent(model, ..., log=EventLog.open(path))   # restore
    agent.unfinished_turn    # the message of the cut-off turn, or None
    agent.resume()           # continue it -> TurnResult for the whole turn

- Restoring leaves an unfinished turn open and writes nothing.
- resume() records TurnResumed, then continues from where the log stops. It never
  redoes a model call that finished, or a tool call that has a result.
- A model call that never finished is made again, for the same step.
- A tool call that started but never finished may or may not have taken effect: it
  runs again only if its tool is idempotent; otherwise the model gets an error
  result saying the outcome is unknown, and decides what to do.
- send() and resume() run the same loop; they differ only in the event that enters it.
- send() on an unfinished turn abandons it first (TurnFailed "Abandoned").
- resume() without an unfinished turn is refused, and nothing is written.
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
    TurnResumed,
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
from agentruntimelab.model import ModelError, ScriptedModel
from agentruntimelab.tools import Tool, ToolSpec

PROMPT = "Be brief."


def make_tools(ran: list[str]) -> list[Tool]:
    """multiply is idempotent; send_email is not. Every execution is noted in ran."""

    def multiply(a: float, b: float) -> str:
        ran.append("multiply")
        return str(a * b)

    def send_email(to: str) -> str:
        ran.append(f"send_email:{to}")
        return f"sent to {to}"

    def spec(name: str) -> ToolSpec:
        return ToolSpec(name=name, description=f"The {name} tool.", parameters={})

    return [
        Tool(spec("multiply"), multiply, idempotent=True),
        Tool(spec("send_email"), send_email),
    ]


def session(max_steps: int = 10) -> SessionStarted:
    return SessionStarted(PROMPT, ("multiply", "send_email"), max_steps)


def agent_on(
    path: Path, *script: ModelResponse | Exception, max_steps: int = 10
) -> tuple[Agent, ScriptedModel, list[str]]:
    """An agent restored from the log at path, its model, and the tools it ran."""
    model = ScriptedModel(script)
    ran: list[str] = []
    agent = Agent(
        model,
        system_prompt=PROMPT,
        tools=make_tools(ran),
        max_steps=max_steps,
        log=EventLog.open(path),
    )
    return agent, model, ran


def write_log(path: Path, events: list[Event]) -> None:
    """What a process leaves behind if it is killed right after the last event."""
    with EventLog.open(path) as log:
        for event in events:
            log.append(event)


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(1, 1), "end_turn")


def asks(*tool_calls: ToolCall) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=tool_calls), Usage(2, 2), "tool_use")


USER = UserMessage("2x3, then email bob")
MUL = ToolCall(id="c1", name="multiply", arguments={"a": 2, "b": 3})
EMAIL = ToolCall(id="c2", name="send_email", arguments={"to": "bob"})
R_MUL = ToolResultMessage(call_id="c1", name="multiply", content="6")
R_EMAIL = ToolResultMessage(call_id="c2", name="send_email", content="sent to bob")
ASK_BOTH = asks(MUL, EMAIL)

STARTED: list[Event] = [session(), TurnStarted(USER)]
ASKED: list[Event] = [*STARTED, ModelCallStarted(1), ModelCallFinished(1, ASK_BOTH)]
MUL_DONE: list[Event] = [*ASKED, ToolCallStarted(MUL), ToolCallFinished(R_MUL)]


def after_resume(agent: Agent) -> tuple[Event, ...]:
    """The events the resuming process recorded, from TurnResumed on."""
    events = agent.log.events
    return events[events.index(TurnResumed()) :]


# --- restoring an unfinished turn ---------------------------------------------------


def test_restoring_leaves_an_unfinished_turn_open_and_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, [*STARTED, ModelCallStarted(1)])
    before = path.read_bytes()

    agent, _, _ = agent_on(path)
    agent.log.close()

    assert agent.unfinished_turn == USER
    assert path.read_bytes() == before


def test_an_unfinished_turn_keeps_its_completed_steps_in_history(tmp_path: Path) -> None:
    """Per-step commit: the multiply step finished, so it is history already."""
    path = tmp_path / "session.jsonl"
    one_step = [*STARTED, ModelCallStarted(1), ModelCallFinished(1, asks(MUL))]
    write_log(path, [*one_step, ToolCallStarted(MUL), ToolCallFinished(R_MUL), ModelCallStarted(2)])

    agent, _, _ = agent_on(path)
    agent.log.close()

    assert agent.history == (USER, asks(MUL).message, R_MUL)


def test_there_is_no_unfinished_turn_between_turns(tmp_path: Path) -> None:
    agent, _, _ = agent_on(tmp_path / "session.jsonl", reply("hi"))
    assert agent.unfinished_turn is None

    agent.send("hello")
    agent.log.close()

    assert agent.unfinished_turn is None


# --- resume continues where the log stops -------------------------------------------


def test_a_model_call_that_never_finished_is_made_again_for_the_same_step(
    tmp_path: Path,
) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, [*STARTED, ModelCallStarted(1)])

    agent, model, _ = agent_on(path, reply("6, and sent"))
    result = agent.resume()
    agent.log.close()

    assert result.text == "6, and sent"
    assert model.requests[0].messages == (USER,)
    assert after_resume(agent) == (
        TurnResumed(),
        ModelCallStarted(1),
        ModelCallFinished(1, reply("6, and sent")),
        TurnFinished(stop_reason="end_turn", text="6, and sent"),
    )


def test_requested_tool_calls_that_never_started_are_run(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, ASKED)

    agent, model, ran = agent_on(path, reply("done"))
    agent.resume()
    agent.log.close()

    assert ran == ["multiply", "send_email:bob"]
    assert model.requests[0].messages == (USER, ASK_BOTH.message, R_MUL, R_EMAIL)


def test_a_tool_call_with_a_result_is_not_run_again(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, MUL_DONE)

    agent, _, ran = agent_on(path, reply("done"))
    agent.resume()
    agent.log.close()

    assert ran == ["send_email:bob"]


def test_an_interrupted_idempotent_tool_call_is_run_again(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, [*ASKED, ToolCallStarted(MUL)])  # killed while multiply ran

    agent, _, ran = agent_on(path, reply("done"))
    agent.resume()
    agent.log.close()

    assert ran == ["multiply", "send_email:bob"]
    # Its ToolCallStarted is already in the log, before TurnResumed: not recorded twice.
    assert after_resume(agent)[:2] == (TurnResumed(), ToolCallFinished(R_MUL))


def test_an_interrupted_tool_call_that_is_not_idempotent_is_not_run_again(
    tmp_path: Path,
) -> None:
    """The email may have been sent before the process died: sending again could
    send it twice. The model is told the outcome is unknown instead."""
    path = tmp_path / "session.jsonl"
    write_log(path, [*MUL_DONE, ToolCallStarted(EMAIL)])  # killed while sending

    agent, model, ran = agent_on(path, reply("I may have emailed bob; please check."))
    agent.resume()
    agent.log.close()

    assert ran == []
    result = model.requests[0].messages[-1]
    assert isinstance(result, ToolResultMessage)
    assert (result.call_id, result.name, result.is_error) == ("c2", "send_email", True)
    assert "may or may not have taken effect" in result.content


def test_a_turn_that_has_its_answer_finishes_without_calling_the_model(
    tmp_path: Path,
) -> None:
    """Killed between the answer and TurnFinished: the answer is in the log."""
    path = tmp_path / "session.jsonl"
    write_log(path, [*STARTED, ModelCallStarted(1), ModelCallFinished(1, reply("6"))])

    agent, model, _ = agent_on(path)  # an empty script: any model call would fail
    result = agent.resume()
    agent.log.close()

    assert result.text == "6"
    assert model.requests == []
    assert after_resume(agent) == (
        TurnResumed(),
        TurnFinished(stop_reason="end_turn", text="6"),
    )


def test_a_turn_out_of_steps_finishes_without_calling_the_model(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    one_step: list[Event] = [session(max_steps=1), TurnStarted(USER), ModelCallStarted(1)]
    write_log(path, [*one_step, ModelCallFinished(1, asks(MUL)), ToolCallStarted(MUL)])

    agent, model, _ = agent_on(path, max_steps=1)
    result = agent.resume()
    agent.log.close()

    assert result.stop_reason == "max_steps"
    assert model.requests == []


def test_a_resumed_turn_result_covers_the_whole_turn(tmp_path: Path) -> None:
    """Messages and usage from before the crash belong to the turn too."""
    path = tmp_path / "session.jsonl"
    write_log(path, [*MUL_DONE, ToolCallStarted(EMAIL), ToolCallFinished(R_EMAIL)])

    agent, _, _ = agent_on(path, reply("6, and sent"))
    result = agent.resume()
    agent.log.close()

    assert result.messages == (
        USER,
        ASK_BOTH.message,
        R_MUL,
        R_EMAIL,
        AssistantMessage("6, and sent"),
    )
    assert result.usage == Usage(3, 3)  # step 1 (before the crash) + step 2
    assert agent.history == result.messages


def test_a_resumed_turn_that_fails_is_closed_as_failed(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, [*STARTED, ModelCallStarted(1)])

    agent, _, _ = agent_on(path, ModelError("down", status_code=503))
    with pytest.raises(ModelError):
        agent.resume()
    agent.log.close()

    assert agent.log.events[-1] == TurnFailed(error_type="ModelError", message="down")
    assert agent.unfinished_turn is None


def test_a_turn_can_be_resumed_again_after_a_second_crash(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, [*STARTED, ModelCallStarted(1), TurnResumed(), ModelCallStarted(1)])

    agent, _, _ = agent_on(path, reply("third time lucky"))
    result = agent.resume()
    agent.log.close()

    assert result.text == "third time lucky"
    assert agent.log.events.count(TurnResumed()) == 2


def test_send_and_resume_run_the_same_loop(tmp_path: Path) -> None:
    """A turn cut off right after it started, resumed, does exactly what a fresh
    send would have done: only the event that enters the loop differs."""
    script = [ASK_BOTH, reply("done")]
    fresh = Agent(ScriptedModel(script), system_prompt=PROMPT, tools=make_tools([]))
    fresh.send(USER.content)
    path = tmp_path / "session.jsonl"
    write_log(path, STARTED)

    resumed, _, _ = agent_on(path, *script)
    resumed.resume()
    resumed.log.close()

    sent = fresh.log.events
    assert after_resume(resumed)[1:] == sent[sent.index(TurnStarted(USER)) + 1 :]


# --- other ways in ------------------------------------------------------------------


def test_sending_a_new_message_abandons_the_unfinished_turn(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    write_log(path, [*STARTED, ModelCallStarted(1)])

    agent, model, _ = agent_on(path, reply("hi"))
    result = agent.send("hello")
    agent.log.close()

    assert result.text == "hi"
    assert model.requests[0].messages == (UserMessage("hello"),)  # the lost turn is gone
    abandoned, started = agent.log.events[3:5]
    assert isinstance(abandoned, TurnFailed)
    assert abandoned.error_type == "Abandoned"
    assert started == TurnStarted(UserMessage("hello"))


def test_resume_without_an_unfinished_turn_is_refused_and_writes_nothing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "session.jsonl"
    agent, model, _ = agent_on(path, reply("hi"))
    agent.send("hello")
    before = path.read_bytes()

    with pytest.raises(ValueError):
        agent.resume()
    agent.log.close()

    assert path.read_bytes() == before
    assert len(model.requests) == 1
