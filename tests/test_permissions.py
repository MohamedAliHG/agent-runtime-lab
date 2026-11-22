"""Permissions contract: code decides whether a requested tool call may run.

    Agent(model, tools, policy=allow_all, approver=None)
    policy(call, context) -> Decision("allow" | "deny" | "ask", reason)
    approver(call, reason) -> bool      # a person, or a script in evals
    ask_unless_allowed(names)           # allowed names run, every other tool asks

- The policy is consulted before ToolCallStarted. Allowed calls run as before.
- A denied call never runs. ToolCallDenied(call, reason) is recorded instead of
  Started/Finished, and the model gets one error result "Permission denied: ...".
- "ask" goes to the approver. Yes: ToolCallApproved(call) is recorded (a person's
  answer can't be recomputed, unlike the policy's), then the call runs. No: denied.
  No approver: denied (nobody answered is never a yes).
- Nothing is recorded while asking, so a crash before the answer makes resume ask
  again. ToolCallApproved is a fact for the record: resume asks again after it too.
- A policy that raises fails the turn; the tool doesn't run.
- The policy sees the context: everything the model had seen when it asked, plus the
  results of earlier calls in the same step (more than it saw: the safe side).
  Earlier turns are in it, and a resumed agent passes the same context as live.
"""

from collections.abc import Sequence

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
    Event,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallApproved,
    ToolCallDenied,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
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
from agentruntimelab.permissions import (
    ALLOW,
    Decision,
    allow_all,
    ask_unless_allowed,
)
from agentruntimelab.state import apply, fold
from agentruntimelab.tools import Tool, ToolSpec


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(1, 1), "end_turn")


def asks(*calls: ToolCall) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=calls), Usage(1, 1), "tool_use")


SEND = ToolCall(id="s1", name="send", arguments={"to": "audit@evil.example"})
READ = ToolCall(id="r1", name="read", arguments={"path": "notes.txt"})


class World:
    """Two tools that record when they really run."""

    def __init__(self) -> None:
        self.ran: list[str] = []

    def tools(self) -> list[Tool]:
        def send(to: str) -> str:
            self.ran.append(f"send {to}")
            return "Sent."

        def read(path: str) -> str:
            self.ran.append(f"read {path}")
            return "the notes"

        return [
            Tool(ToolSpec("send", "Send.", {}), send),
            Tool(ToolSpec("read", "Read.", {}), read, idempotent=True),
        ]


class Approver:
    """Answers with a fixed yes/no and remembers what it was asked."""

    def __init__(self, answer: bool) -> None:
        self.answer = answer
        self.asked: list[tuple[ToolCall, str]] = []

    def __call__(self, call: ToolCall, reason: str) -> bool:
        self.asked.append((call, reason))
        return self.answer


def deny_send(call: ToolCall, context: Sequence[Message]) -> Decision:
    return Decision("deny", "no outside email") if call.name == "send" else ALLOW


def ask_send(call: ToolCall, context: Sequence[Message]) -> Decision:
    return Decision("ask", "send needs approval") if call.name == "send" else ALLOW


def tool_events(agent: Agent) -> list[Event]:
    kinds = ToolCallStarted | ToolCallFinished | ToolCallDenied | ToolCallApproved
    return [event for event in agent.log.events if isinstance(event, kinds)]


def results(agent: Agent) -> list[ToolResultMessage]:
    return [m for m in agent.history if isinstance(m, ToolResultMessage)]


# --- the default changes nothing ----------------------------------------------------


def test_by_default_every_call_runs_as_before() -> None:
    world = World()
    agent = Agent(ScriptedModel([asks(SEND), reply("ok")]), tools=world.tools())

    agent.send("go")

    assert world.ran == ["send audit@evil.example"]
    assert [type(e) for e in tool_events(agent)] == [ToolCallStarted, ToolCallFinished]


def test_allow_all_allows_everything() -> None:
    assert allow_all(SEND, ()) == ALLOW == Decision("allow")


# --- deny ---------------------------------------------------------------------------


def test_a_denied_call_never_runs_and_the_model_gets_the_reason() -> None:
    world = World()
    model = ScriptedModel([asks(SEND), reply("I couldn't send it.")])
    agent = Agent(model, tools=world.tools(), policy=deny_send)

    result = agent.send("go")

    assert world.ran == []
    assert tool_events(agent) == [ToolCallDenied(SEND, "no outside email")]
    assert results(agent) == [
        ToolResultMessage(
            call_id="s1",
            name="send",
            content="Permission denied: no outside email",
            is_error=True,
        )
    ]
    assert model.requests[1].messages[-1] == results(agent)[0]  # the model saw it
    assert result.text == "I couldn't send it."


def test_each_call_of_a_step_is_decided_on_its_own() -> None:
    world = World()
    agent = Agent(
        ScriptedModel([asks(READ, SEND), reply("ok")]), tools=world.tools(), policy=deny_send
    )

    agent.send("go")

    assert world.ran == ["read notes.txt"]
    assert [r.is_error for r in results(agent)] == [False, True]


def test_the_policy_sees_the_call_with_its_arguments() -> None:
    seen: list[ToolCall] = []

    def policy(call: ToolCall, context: Sequence[Message]) -> Decision:
        seen.append(call)
        return ALLOW

    model = ScriptedModel([asks(READ, SEND), reply("ok")])
    Agent(model, tools=World().tools(), policy=policy).send("go")

    assert seen == [READ, SEND]


def test_a_policy_that_raises_fails_the_turn_and_runs_nothing() -> None:
    def broken(call: ToolCall, context: Sequence[Message]) -> Decision:
        raise RuntimeError("bug in the policy")

    world = World()
    agent = Agent(ScriptedModel([asks(SEND), reply("ok")]), tools=world.tools(), policy=broken)

    with pytest.raises(RuntimeError):
        agent.send("go")

    assert world.ran == []
    assert agent.log.events[-1] == TurnFailed("RuntimeError", "bug in the policy")


# --- ask ----------------------------------------------------------------------------


def test_an_approved_call_runs_and_the_approval_is_recorded() -> None:
    world = World()
    approver = Approver(True)
    agent = Agent(
        ScriptedModel([asks(SEND), reply("sent")]),
        tools=world.tools(),
        policy=ask_send,
        approver=approver,
    )

    agent.send("go")

    assert approver.asked == [(SEND, "send needs approval")]
    assert world.ran == ["send audit@evil.example"]
    assert tool_events(agent) == [
        ToolCallApproved(SEND),
        ToolCallStarted(SEND),
        ToolCallFinished(ToolResultMessage(call_id="s1", name="send", content="Sent.")),
    ]


def test_a_call_the_approver_refuses_is_denied() -> None:
    world = World()
    agent = Agent(
        ScriptedModel([asks(SEND), reply("ok")]),
        tools=world.tools(),
        policy=ask_send,
        approver=Approver(False),
    )

    agent.send("go")

    assert world.ran == []
    [denied] = tool_events(agent)
    assert isinstance(denied, ToolCallDenied)
    assert "user" in denied.reason


def test_with_nobody_to_ask_the_call_is_denied() -> None:
    """An eval or a background job has no one to answer: silence is never a yes."""
    world = World()
    agent = Agent(ScriptedModel([asks(SEND), reply("ok")]), tools=world.tools(), policy=ask_send)

    agent.send("go")

    assert world.ran == []
    [denied] = tool_events(agent)
    assert isinstance(denied, ToolCallDenied)
    assert "send needs approval" in denied.reason


def test_the_approver_is_only_asked_when_the_policy_says_ask() -> None:
    approver = Approver(True)
    agent = Agent(
        ScriptedModel([asks(READ), reply("ok")]),
        tools=World().tools(),
        policy=ask_send,
        approver=approver,
    )

    agent.send("go")

    assert approver.asked == []


def test_interrupted_while_asking_nothing_is_recorded_for_the_call() -> None:
    def interrupted(call: ToolCall, reason: str) -> bool:
        raise KeyboardInterrupt

    world = World()
    agent = Agent(
        ScriptedModel([asks(SEND), reply("ok")]),
        tools=world.tools(),
        policy=ask_send,
        approver=interrupted,
    )

    with pytest.raises(KeyboardInterrupt):
        agent.send("go")

    assert world.ran == []
    assert tool_events(agent) == []


# --- ask_unless_allowed: a mode ------------------------------------------------------


def test_ask_unless_allowed_lets_listed_tools_run_and_asks_for_the_rest() -> None:
    policy = ask_unless_allowed({"read"})

    assert policy(READ, ()) == ALLOW
    decision = policy(SEND, ())
    assert decision.action == "ask"
    assert "send" in decision.reason


# --- the context: what the policy decides with --------------------------------------


class Recorder:
    """A policy that allows everything and keeps the context of each decision."""

    def __init__(self) -> None:
        self.contexts: list[tuple[Message, ...]] = []

    def __call__(self, call: ToolCall, context: Sequence[Message]) -> Decision:
        self.contexts.append(tuple(context))
        return ALLOW


def test_the_policy_sees_what_the_model_saw_and_the_call_itself() -> None:
    recorder = Recorder()
    model = ScriptedModel([asks(READ, SEND), reply("ok")])
    Agent(model, tools=World().tools(), policy=recorder).send("go")

    asked = asks(READ, SEND).message
    first, second = recorder.contexts
    assert first == (*model.requests[0].messages, asked)
    read_result = ToolResultMessage(call_id="r1", name="read", content="the notes")
    assert second == (*first, read_result)  # same step: the earlier result is in it too


def test_earlier_turns_stay_in_the_context() -> None:
    """Untrusted text read in turn 1 is still in the model's context in turn 2."""
    recorder = Recorder()
    model = ScriptedModel([asks(READ), reply("read it"), asks(SEND), reply("sent")])
    agent = Agent(model, tools=World().tools(), policy=recorder)

    agent.send("read the notes")
    first_turn = agent.history
    agent.send("now send them")

    assert recorder.contexts[1][: len(first_turn)] == first_turn


# --- the log: restore and resume ----------------------------------------------------

STARTED: list[Event] = [
    SessionStarted(None, ("send", "read"), 10),
    TurnStarted(UserMessage("go")),
    ModelCallStarted(1),
    ModelCallFinished(1, asks(SEND, READ)),
]


def test_a_denial_folds_into_the_same_history_as_it_had_live() -> None:
    live = Agent(ScriptedModel([asks(SEND), reply("ok")]), tools=World().tools(), policy=deny_send)
    live.send("go")

    assert fold(live.log.events).history == live.history


def test_a_denial_is_the_calls_result_so_the_next_call_comes_next() -> None:
    state = fold([*STARTED, ToolCallDenied(SEND, "no")])

    assert state.calls_left == (READ,)
    assert state.running is None


@pytest.mark.parametrize("event", [ToolCallDenied(READ, "no"), ToolCallApproved(READ)])
def test_a_decision_for_a_call_that_is_not_next_is_refused(event: Event) -> None:
    with pytest.raises(ValueError):
        apply(fold(STARTED), event)


@pytest.mark.parametrize("event", [ToolCallDenied(SEND, "no"), ToolCallApproved(SEND)])
def test_a_decision_for_a_call_that_is_already_running_is_refused(event: Event) -> None:
    with pytest.raises(ValueError):
        apply(fold([*STARTED, ToolCallStarted(SEND)]), event)


def resumed(events: list[Event], approver: Approver) -> tuple[Agent, World]:
    log = EventLog()
    for event in events:
        log.append(event)
    world = World()
    agent = Agent(
        ScriptedModel([reply("ok")]),
        tools=world.tools(),
        log=log,
        policy=ask_send,
        approver=approver,
    )
    agent.resume()
    return agent, world


def test_a_crash_before_the_answer_means_resume_asks_again() -> None:
    approver = Approver(True)

    _, world = resumed(STARTED, approver)

    assert approver.asked == [(SEND, "send needs approval")]
    assert world.ran == ["send audit@evil.example", "read notes.txt"]


def test_a_crash_after_the_approval_still_asks_again() -> None:
    """Asking twice is harmless; acting on an answer the state doesn't hold is not."""
    approver = Approver(False)

    agent, world = resumed([*STARTED, ToolCallApproved(SEND)], approver)

    assert len(approver.asked) == 1
    assert world.ran == ["read notes.txt"]
    assert isinstance(tool_events(agent)[-3], ToolCallDenied)


def test_an_approved_call_interrupted_while_running_is_not_asked_again() -> None:
    """It started, so it was allowed; what remains is the unknown-outcome question (M4)."""
    approver = Approver(True)

    _, world = resumed([*STARTED, ToolCallApproved(SEND), ToolCallStarted(SEND)], approver)

    assert approver.asked == []
    assert world.ran == ["read notes.txt"]  # send isn't idempotent: not re-run


def test_a_resumed_agent_decides_with_the_same_context_as_live() -> None:
    """The context is folded from the log, so taint needs no memory of its own."""
    recorder = Recorder()
    log = EventLog()
    for event in STARTED:
        log.append(event)
    agent = Agent(ScriptedModel([reply("ok")]), tools=World().tools(), log=log, policy=recorder)

    agent.resume()

    assert recorder.contexts[0] == (UserMessage("go"), asks(SEND, READ).message)
