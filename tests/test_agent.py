import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.messages import Message, ModelResponse, Usage
from agentruntimelab.model import ModelError, ScriptedModel


def reply(text: str, input_tokens: int = 1, output_tokens: int = 1) -> ModelResponse:
    return ModelResponse(
        message=Message("assistant", text),
        usage=Usage(input_tokens, output_tokens),
        stop_reason="end_turn",
    )


def test_new_agent_has_empty_history_and_no_usage() -> None:
    agent = Agent(ScriptedModel([]))

    assert agent.history == ()
    assert agent.total_usage == Usage(0, 0)


def test_send_returns_reply_and_records_both_turns() -> None:
    agent = Agent(ScriptedModel([reply("Hello Ali")]))

    answer = agent.send("Hi, I'm Ali")

    assert answer == Message("assistant", "Hello Ali")
    assert agent.history == (
        Message("user", "Hi, I'm Ali"),
        Message("assistant", "Hello Ali"),
    )


def test_model_receives_the_full_history_on_every_call() -> None:
    """The model is stateless: the harness must resend everything, every time."""
    model = ScriptedModel([reply("Hello Ali"), reply("Nice"), reply("Ali")])
    agent = Agent(model)

    agent.send("Hi, I'm Ali")
    agent.send("I like chess")
    agent.send("What's my name?")

    assert [len(r.messages) for r in model.requests] == [1, 3, 5]
    assert model.requests[2].messages == (
        Message("user", "Hi, I'm Ali"),
        Message("assistant", "Hello Ali"),
        Message("user", "I like chess"),
        Message("assistant", "Nice"),
        Message("user", "What's my name?"),
    )


def test_system_prompt_is_sent_every_call_but_never_stored_in_history() -> None:
    model = ScriptedModel([reply("a"), reply("b")])
    agent = Agent(model, system_prompt="Be terse.")

    agent.send("one")
    agent.send("two")

    assert [r.system for r in model.requests] == ["Be terse.", "Be terse."]
    assert all(m.content != "Be terse." for m in agent.history)


def test_no_system_prompt_sends_none() -> None:
    model = ScriptedModel([reply("a")])
    Agent(model).send("hi")

    assert model.requests[0].system is None


def test_usage_accumulates_across_turns() -> None:
    agent = Agent(ScriptedModel([reply("a", 10, 2), reply("b", 15, 3)]))

    agent.send("one")
    agent.send("two")

    assert agent.total_usage == Usage(25, 5)


def test_failed_call_leaves_agent_unchanged() -> None:
    """send() is all-or-nothing: no orphan user message after a model failure."""
    model = ScriptedModel([reply("first"), ModelError("down", status_code=503), reply("second")])
    agent = Agent(model)
    agent.send("one")
    before_history, before_usage = agent.history, agent.total_usage

    with pytest.raises(ModelError):
        agent.send("lost")

    assert agent.history == before_history
    assert agent.total_usage == before_usage

    # The agent still works, and the failed message was never resent.
    agent.send("two")
    assert Message("user", "lost") not in model.requests[2].messages
    assert model.requests[2].messages[-1] == Message("user", "two")


def test_agents_sharing_a_model_do_not_share_history() -> None:
    model = ScriptedModel([reply("for A"), reply("for B")])
    a = Agent(model)
    b = Agent(model)

    a.send("My password is hunter2")
    b.send("What did I just tell you?")

    assert model.requests[1].messages == (Message("user", "What did I just tell you?"),)
    assert len(a.history) == 2
    assert len(b.history) == 2


def test_history_is_a_snapshot_callers_cannot_mutate() -> None:
    agent = Agent(ScriptedModel([reply("a"), reply("b")]))
    agent.send("one")

    snapshot = agent.history
    with pytest.raises(AttributeError):
        snapshot.append(Message("user", "injected"))  # type: ignore[attr-defined]

    agent.send("two")
    assert len(snapshot) == 2  # the earlier snapshot did not change
    assert len(agent.history) == 4
