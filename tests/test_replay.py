"""Replay contract: a recorded run re-executes offline, with the model's answers from the log.

Replay freezes the model and re-runs everything else, so it answers questions
about the harness and the tools ("does my fix change this run?"), never about the
model ("would it answer differently?"). Tools really execute again.

A summary is the model's answer too (M8): it is replayed at its place in the log,
and so is a failed summary call. The replaying agent must compact as the original
did; given a different Compaction, the answers shift, silently.
"""

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.context import Compaction
from agentruntimelab.events import (
    CompactionFailed,
    ContextCompacted,
    ModelCallFinished,
    ToolCallFinished,
)
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    Usage,
)
from agentruntimelab.model import ModelError, ScriptedModel
from agentruntimelab.replay import recorded_inputs, replay_model
from agentruntimelab.tools import Tool, ToolSpec

SPEC = ToolSpec(name="multiply", description="Multiply two numbers.", parameters={})


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(5, 1), "end_turn")


def calls(*tool_calls: ToolCall) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=tool_calls), Usage(7, 2), "tool_use")


def multiply_call(call_id: str, a: float, b: float) -> ToolCall:
    return ToolCall(id=call_id, name="multiply", arguments={"a": a, "b": b})


def multiply(a: float, b: float) -> str:
    if a == 0 and b == 0:
        raise KeyboardInterrupt  # stand-in for Ctrl-C arriving mid-tool
    return str(a * b)


MULTIPLY = Tool(spec=SPEC, function=multiply)


def drive(agent: Agent, inputs: list[str]) -> None:
    """Send every input, as a user would, carrying on after model errors."""
    for text in inputs:
        try:
            agent.send(text)
        except ModelError:
            pass


def record(script: list[ModelResponse | Exception], inputs: list[str]) -> Agent:
    """Run an 'original' agent; in real use this would be a live Groq run."""
    agent = Agent(ScriptedModel(script), system_prompt="Be terse.", tools=[MULTIPLY])
    drive(agent, inputs)
    return agent


def replay(original: Agent, tools: list[Tool] | None = None) -> Agent:
    events = original.log.events
    agent = Agent(replay_model(events), system_prompt="Be terse.", tools=tools or [MULTIPLY])
    drive(agent, recorded_inputs(events))
    return agent


def test_replay_reproduces_history_and_events_exactly() -> None:
    original = record(
        [reply("hi"), calls(multiply_call("c1", 2, 3)), reply("6")],
        ["hello", "2x3?"],
    )

    replayed = replay(original)

    assert replayed.history == original.history
    assert replayed.log.events == original.log.events  # events carry no timestamps
    assert replayed.total_usage == original.total_usage


def test_replay_reproduces_a_model_failure_at_the_same_step() -> None:
    original = record(
        [
            calls(multiply_call("c1", 2, 3)),
            ModelError("down", status_code=503),  # turn 1 fails on step 2
            calls(multiply_call("c2", 2, 3)),  # the user's retry runs the tool again
            reply("6"),
        ],
        ["2x3?", "2x3?"],
    )

    replayed = replay(original)

    assert replayed.log.events == original.log.events
    assert replayed.history == original.history


def test_recorded_inputs_include_failed_turns_and_retries() -> None:
    original = record(
        [ModelError("down", status_code=503), reply("hi")],
        ["hello", "hello"],
    )

    assert recorded_inputs(original.log.events) == ["hello", "hello"]


def test_replay_reruns_tools_so_a_changed_tool_diverges_silently() -> None:
    """The limitation, pinned down: tool output changes, the model's answer doesn't."""
    original = record([calls(multiply_call("c1", 2, 3)), reply("It's 6.")], ["2x3?"])
    broken = Tool(spec=SPEC, function=lambda a, b: "7")

    replayed = replay(original, tools=[broken])

    tool_results = [
        e.result.content for e in replayed.log.events if isinstance(e, ToolCallFinished)
    ]
    final = [e for e in replayed.log.events if isinstance(e, ModelCallFinished)][-1]
    assert tool_results == ["7"]  # the tool really ran again, with the new code...
    assert final.response.message.content == "It's 6."  # ...but the model's answer is frozen


def test_log_with_a_non_model_error_failure_is_refused() -> None:
    original = Agent(ScriptedModel([reply("hi")]))
    original.send("hello")
    with pytest.raises(RuntimeError):  # ScriptedModel is exhausted: not a ModelError
        original.send("again")

    with pytest.raises(ValueError):
        replay_model(original.log.events)


def test_log_with_an_interrupted_turn_is_refused() -> None:
    original = Agent(ScriptedModel([calls(multiply_call("c1", 0, 0))]), tools=[MULTIPLY])
    with pytest.raises(KeyboardInterrupt):
        original.send("go")

    with pytest.raises(ValueError):
        replay_model(original.log.events)


# --- compaction (M8) -------------------------------------------------------------------

COMPACT = Compaction(threshold=5, keep=1)  # calls() measures 7: due once 2 steps exist
BUSY = ModelError("busy", status_code=503, retryable=True)
EMPTY = ModelResponse(AssistantMessage(" "), Usage(9, 1), "end_turn")  # a failure, retried
SUMMARY = ModelResponse(AssistantMessage("2x3 = 6 so far."), Usage(9, 4), "end_turn")


def compacting(model: ScriptedModel, compaction: Compaction | None = COMPACT) -> Agent:
    return Agent(
        model,
        system_prompt="Be terse.",
        tools=[MULTIPLY],
        compaction=compaction,
        sleep=lambda seconds: None,
    )


def record_compacting() -> Agent:
    script: list[ModelResponse | Exception] = [
        calls(multiply_call("c1", 2, 3)),
        calls(multiply_call("c2", 6, 7)),
        BUSY,
        EMPTY,
        SUMMARY,
        reply("42"),
    ]
    original = compacting(ScriptedModel(script))
    drive(original, ["2x3, then times 7?"])
    return original


def test_replay_reproduces_a_run_that_compacted() -> None:
    original = record_compacting()
    kinds = [type(e) for e in original.log.events]
    assert kinds.count(CompactionFailed) == 2 and kinds.count(ContextCompacted) == 1

    events = original.log.events
    replayed = compacting(replay_model(events))
    drive(replayed, recorded_inputs(events))

    assert replayed.log.events == original.log.events
    assert replayed.history == original.history
    assert replayed.total_usage == original.total_usage


def test_replay_without_the_same_compaction_diverges_silently() -> None:
    """The limitation, pinned down: the summary is served as the next step's answer."""
    events = record_compacting().log.events

    replayed = compacting(replay_model(events), compaction=None)
    drive(replayed, recorded_inputs(events))

    assert replayed.log.events != events
    assert not any(isinstance(e, ContextCompacted) for e in replayed.log.events)
