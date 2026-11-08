"""Agent contract: a stateful harness running a tool loop over a stateless model."""

import pytest

from agentruntimelab.agent import Agent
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


def reply(text: str, input_tokens: int = 1, output_tokens: int = 1) -> ModelResponse:
    return ModelResponse(
        message=AssistantMessage(text),
        usage=Usage(input_tokens, output_tokens),
        stop_reason="end_turn",
    )


def calls(*tool_calls: ToolCall, input_tokens: int = 1, output_tokens: int = 1) -> ModelResponse:
    """A model response that requests tools instead of answering."""
    return ModelResponse(
        message=AssistantMessage(tool_calls=tool_calls),
        usage=Usage(input_tokens, output_tokens),
        stop_reason="tool_use",
    )


def multiply_call(call_id: str, a: float, b: float) -> ToolCall:
    return ToolCall(id=call_id, name="multiply", arguments={"a": a, "b": b})


MULTIPLY_SPEC = ToolSpec(
    name="multiply",
    description="Multiply two numbers.",
    parameters={
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    },
)


def make_multiply(executions: list[tuple[float, float]] | None = None) -> Tool:
    """A multiply tool that records each execution (a stand-in for a side effect)."""

    def multiply(a: float, b: float) -> str:
        if executions is not None:
            executions.append((a, b))
        return str(a * b)

    return Tool(spec=MULTIPLY_SPEC, function=multiply)


# --- M1 guarantees, still true without tools -----------------------------------


def test_new_agent_has_empty_history_and_no_usage() -> None:
    agent = Agent(ScriptedModel([]))

    assert agent.history == ()
    assert agent.total_usage == Usage(0, 0)


def test_send_returns_reply_and_records_both_turns() -> None:
    agent = Agent(ScriptedModel([reply("Hello Ali")]))

    result = agent.send("Hi, I'm Ali")

    assert result.text == "Hello Ali"
    assert result.stop_reason == "end_turn"
    assert agent.history == (UserMessage("Hi, I'm Ali"), AssistantMessage("Hello Ali"))


def test_model_receives_the_full_history_on_every_call() -> None:
    """The model is stateless: the harness must resend everything, every time."""
    model = ScriptedModel([reply("Hello Ali"), reply("Nice"), reply("Ali")])
    agent = Agent(model)

    agent.send("Hi, I'm Ali")
    agent.send("I like chess")
    agent.send("What's my name?")

    assert [len(r.messages) for r in model.requests] == [1, 3, 5]
    assert model.requests[2].messages == (
        UserMessage("Hi, I'm Ali"),
        AssistantMessage("Hello Ali"),
        UserMessage("I like chess"),
        AssistantMessage("Nice"),
        UserMessage("What's my name?"),
    )


def test_system_prompt_is_sent_every_call_but_never_stored_in_history() -> None:
    model = ScriptedModel([reply("a"), reply("b")])
    agent = Agent(model, system_prompt="Be terse.")

    agent.send("one")
    agent.send("two")

    assert [r.system for r in model.requests] == ["Be terse.", "Be terse."]
    assert all(getattr(m, "content", None) != "Be terse." for m in agent.history)


def test_no_system_prompt_sends_none() -> None:
    model = ScriptedModel([reply("a")])
    Agent(model).send("hi")

    assert model.requests[0].system is None


def test_usage_accumulates_across_turns() -> None:
    agent = Agent(ScriptedModel([reply("a", 10, 2), reply("b", 15, 3)]))

    first = agent.send("one")
    second = agent.send("two")

    assert first.usage == Usage(10, 2)  # per turn
    assert second.usage == Usage(15, 3)
    assert agent.total_usage == Usage(25, 5)  # per agent


def test_failed_first_call_leaves_agent_unchanged() -> None:
    """Nothing happened in the world yet, so the turn is all-or-nothing."""
    model = ScriptedModel([reply("first"), ModelError("down", status_code=503), reply("second")])
    agent = Agent(model)
    agent.send("one")
    before_history, before_usage = agent.history, agent.total_usage

    with pytest.raises(ModelError):
        agent.send("lost")

    assert agent.history == before_history
    assert agent.total_usage == before_usage

    agent.send("two")
    assert UserMessage("lost") not in model.requests[2].messages
    assert model.requests[2].messages[-1] == UserMessage("two")


def test_agents_sharing_a_model_do_not_share_history() -> None:
    model = ScriptedModel([reply("for A"), reply("for B")])
    a = Agent(model)
    b = Agent(model)

    a.send("My password is hunter2")
    b.send("What did I just tell you?")

    assert model.requests[1].messages == (UserMessage("What did I just tell you?"),)
    assert len(a.history) == 2
    assert len(b.history) == 2


def test_history_is_a_snapshot_callers_cannot_mutate() -> None:
    agent = Agent(ScriptedModel([reply("a"), reply("b")]))
    agent.send("one")

    snapshot = agent.history
    with pytest.raises(AttributeError):
        snapshot.append(UserMessage("injected"))  # type: ignore[attr-defined]

    agent.send("two")
    assert len(snapshot) == 2
    assert len(agent.history) == 4


def test_max_tokens_stop_reason_is_visible_to_the_caller() -> None:
    """M1's blind spot: a truncated answer must be distinguishable from a complete one."""
    truncated = ModelResponse(AssistantMessage("The answer is"), Usage(1, 64), "max_tokens")
    agent = Agent(ScriptedModel([truncated]))

    result = agent.send("Explain TCP in detail.")

    assert result.text == "The answer is"
    assert result.stop_reason == "max_tokens"


# --- the tool loop ---------------------------------------------------------------


def test_tool_specs_are_sent_on_every_model_call() -> None:
    model = ScriptedModel([calls(multiply_call("c1", 6, 7)), reply("42")])
    agent = Agent(model, tools=[make_multiply()])

    agent.send("6 times 7?")

    assert [r.tools for r in model.requests] == [(MULTIPLY_SPEC,), (MULTIPLY_SPEC,)]


def test_tool_call_is_executed_and_its_result_fed_back_to_the_model() -> None:
    executions: list[tuple[float, float]] = []
    model = ScriptedModel([calls(multiply_call("c1", 1847, 293)), reply("541171")])
    agent = Agent(model, tools=[make_multiply(executions)])

    result = agent.send("What's 1847 x 293?")

    assert executions == [(1847, 293)]
    assert result.text == "541171"
    assert result.stop_reason == "end_turn"
    # The second call carries the model's own request AND our result, paired by id.
    assert model.requests[1].messages == (
        UserMessage("What's 1847 x 293?"),
        AssistantMessage(tool_calls=(multiply_call("c1", 1847, 293),)),
        ToolResultMessage(call_id="c1", name="multiply", content="541171"),
    )


def test_turn_messages_and_history_record_the_whole_trajectory() -> None:
    model = ScriptedModel([reply("hi"), calls(multiply_call("c1", 2, 3)), reply("6")])
    agent = Agent(model, tools=[make_multiply()])
    agent.send("hello")

    result = agent.send("2 times 3?")

    expected_turn = (
        UserMessage("2 times 3?"),
        AssistantMessage(tool_calls=(multiply_call("c1", 2, 3),)),
        ToolResultMessage(call_id="c1", name="multiply", content="6"),
        AssistantMessage("6"),
    )
    assert result.messages == expected_turn  # only this turn
    assert agent.history[2:] == expected_turn  # appended after the earlier turn


def test_all_parallel_tool_calls_run_before_the_next_model_call() -> None:
    executions: list[tuple[float, float]] = []
    model = ScriptedModel(
        [calls(multiply_call("c1", 2, 3), multiply_call("c2", 4, 5)), reply("6 and 20")]
    )
    agent = Agent(model, tools=[make_multiply(executions)])

    agent.send("2x3 and 4x5?")

    assert executions == [(2, 3), (4, 5)]
    assert model.requests[1].messages[-2:] == (
        ToolResultMessage(call_id="c1", name="multiply", content="6"),
        ToolResultMessage(call_id="c2", name="multiply", content="20"),
    )


def test_tool_errors_are_fed_back_and_the_loop_continues() -> None:
    bad_call = ToolCall(id="c1", name="divide", arguments={"a": 1, "b": 0})
    model = ScriptedModel([calls(bad_call), reply("I can't divide here.")])
    agent = Agent(model, tools=[make_multiply()])

    result = agent.send("1 / 0?")

    tool_result = model.requests[1].messages[-1]
    assert isinstance(tool_result, ToolResultMessage)
    assert tool_result.is_error
    assert tool_result.call_id == "c1"
    assert result.text == "I can't divide here."


def test_turn_usage_sums_every_model_call_in_the_loop() -> None:
    model = ScriptedModel(
        [
            calls(multiply_call("c1", 2, 3), input_tokens=100, output_tokens=10),
            reply("6", input_tokens=130, output_tokens=5),
        ]
    )
    agent = Agent(model, tools=[make_multiply()])

    result = agent.send("2x3?")

    assert result.usage == Usage(230, 15)
    assert agent.total_usage == Usage(230, 15)


# --- the harness, not the model, guarantees the loop ends ------------------------


def test_loop_stops_at_max_steps() -> None:
    executions: list[tuple[float, float]] = []
    model = ScriptedModel([calls(multiply_call(f"c{i}", i, i)) for i in range(10)])
    agent = Agent(model, tools=[make_multiply(executions)], max_steps=3)

    result = agent.send("loop forever")

    assert len(model.requests) == 3
    assert len(executions) == 3
    assert result.stop_reason == "max_steps"
    assert result.text == ""
    # Every call still got its result: history stays valid for the next send().
    assert isinstance(agent.history[-1], ToolResultMessage)


def test_agent_keeps_working_after_max_steps() -> None:
    model = ScriptedModel([calls(multiply_call("c1", 1, 1)), reply("ok")])
    agent = Agent(model, tools=[make_multiply()], max_steps=1)

    assert agent.send("first").stop_reason == "max_steps"
    assert agent.send("second").text == "ok"
    assert model.requests[1].messages[-1] == UserMessage("second")


# --- failures after side effects: the record must follow reality ----------------


def test_failure_mid_loop_keeps_completed_steps() -> None:
    executions: list[tuple[float, float]] = []
    model = ScriptedModel(
        [
            calls(multiply_call("c1", 2, 3), input_tokens=50, output_tokens=5),
            ModelError("down", status_code=503),
        ]
    )
    agent = Agent(model, tools=[make_multiply(executions)])

    with pytest.raises(ModelError):
        agent.send("2x3?")

    assert executions == [(2, 3)]  # the side effect really happened...
    assert agent.history == (  # ...so the history says so
        UserMessage("2x3?"),
        AssistantMessage(tool_calls=(multiply_call("c1", 2, 3),)),
        ToolResultMessage(call_id="c1", name="multiply", content="6"),
    )
    assert agent.total_usage == Usage(50, 5)  # the successful call was really paid for


# --- construction ------------------------------------------------------------------


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(ValueError):
        Agent(ScriptedModel([]), tools=[make_multiply(), make_multiply()])


def test_max_steps_must_be_positive() -> None:
    with pytest.raises(ValueError):
        Agent(ScriptedModel([]), max_steps=0)
