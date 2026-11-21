"""Retry contract: a model call that failed for a passing reason is made again.

    Agent(model, ..., retry=RetryPolicy(max_attempts=4, base_delay=1.0, max_delay=30.0),
          sleep=time.sleep)
    RetryPolicy.delay(error, attempt) -> seconds to wait before the next attempt, or None

- The provider says whether a failure may pass (ModelError.retryable) and how long
  the server asked us to wait (retry_after). The agent's policy decides what to do.
- Only retryable ModelErrors are retried: never other ModelErrors, never other
  exceptions (a bug stays a bug).
- The wait is the server's Retry-After if it gave one, or exponential backoff with
  full jitter: random in [0, min(max_delay, base_delay * 2 ** (attempt - 1))].
  A Retry-After above max_delay means giving up at once instead of freezing.
- After max_attempts attempts, the last error is raised and the turn fails.
- Every attempt is in the log: ModelCallStarted, ModelCallFailed (with retryable
  and retry_after), then ModelCallStarted again for the SAME step. Retries are not
  steps: max_steps counts model calls that finished.
- The failure is recorded before waiting, so a process killed during the wait
  leaves a log that resume() continues by calling the model again.
- Replay rebuilds the recorded errors, so a replayed run retries the same way.
"""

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
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelError, RetryPolicy, ScriptedModel
from agentruntimelab.replay import recorded_inputs, replay_model
from agentruntimelab.tools import Tool, ToolSpec


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(1, 1), "end_turn")


def rate_limited(retry_after: float | None = 2.0) -> ModelError:
    return ModelError("429 slow down", status_code=429, retryable=True, retry_after=retry_after)


def down(message: str = "503 overloaded") -> ModelError:
    return ModelError(message, status_code=503, retryable=True)


BAD_KEY = ModelError("401 invalid key", status_code=401)

MUL = ToolCall(id="c1", name="multiply", arguments={"a": 2, "b": 3})
ASK_MUL = ModelResponse(AssistantMessage(tool_calls=(MUL,)), Usage(2, 2), "tool_use")
R_MUL = ToolResultMessage(call_id="c1", name="multiply", content="6")
MULTIPLY = Tool(
    ToolSpec(name="multiply", description="Multiply.", parameters={}),
    lambda a, b: str(a * b),
)


def agent_with(
    *script: ModelResponse | Exception,
    policy: RetryPolicy | None = None,
    max_steps: int = 10,
    log: EventLog | None = None,
) -> tuple[Agent, ScriptedModel, list[float]]:
    """An agent, its model, and the waits it asked for (recorded, never slept)."""
    model = ScriptedModel(script)
    waits: list[float] = []
    agent = Agent(
        model,
        tools=[MULTIPLY],
        max_steps=max_steps,
        log=log,
        retry=policy or RetryPolicy(),
        sleep=waits.append,
    )
    return agent, model, waits


def turn_events(agent: Agent) -> tuple[Event, ...]:
    """The events after SessionStarted."""
    return agent.log.events[1:]


# --- the policy: whether to retry, and how long to wait -----------------------------


def test_a_failure_that_is_not_retryable_is_never_retried() -> None:
    assert RetryPolicy().delay(BAD_KEY, attempt=1) is None


def test_the_servers_retry_after_is_waited_exactly() -> None:
    assert RetryPolicy(max_delay=30).delay(rate_limited(2.0), attempt=1) == 2.0
    assert RetryPolicy(max_delay=30).delay(rate_limited(30.0), attempt=1) == 30.0


def test_a_retry_after_above_the_cap_means_giving_up() -> None:
    """A daily limit can say 'in 20 minutes': fail now rather than freeze."""
    assert RetryPolicy(max_delay=30).delay(rate_limited(1200.0), attempt=1) is None


def test_there_are_at_most_max_attempts_attempts() -> None:
    policy = RetryPolicy(max_attempts=3)

    assert policy.delay(down(), attempt=2) is not None
    assert policy.delay(down(), attempt=3) is None
    assert RetryPolicy(max_attempts=1).delay(down(), attempt=1) is None  # never retry


def test_backoff_is_random_below_a_bound_that_doubles_up_to_the_cap() -> None:
    policy = RetryPolicy(max_attempts=10, base_delay=1.0, max_delay=5.0)
    bounds = {1: 1.0, 2: 2.0, 3: 4.0, 4: 5.0, 5: 5.0}  # 8 and 16 capped at 5

    for attempt, bound in bounds.items():
        waits = [policy.delay(down(), attempt) for _ in range(200)]
        numbers = [w for w in waits if w is not None]
        assert len(numbers) == 200
        assert all(0 <= w <= bound for w in numbers)
        assert len(set(numbers)) > 1  # jitter: not the same wait every time
        assert max(numbers) > bound / 2  # it uses the whole range, so the bound grows


# --- the agent: retrying a model call -----------------------------------------------


def test_a_retryable_failure_is_retried_and_the_turn_succeeds() -> None:
    agent, _, waits = agent_with(rate_limited(2.0), reply("hi"))

    result = agent.send("hello")

    assert result.text == "hi"
    assert waits == [2.0]
    assert turn_events(agent) == (
        TurnStarted(UserMessage("hello")),
        ModelCallStarted(1),
        ModelCallFailed(
            step=1,
            error_type="ModelError",
            message="429 slow down",
            status_code=429,
            retryable=True,
            retry_after=2.0,
        ),
        ModelCallStarted(1),  # the same step again
        ModelCallFinished(1, reply("hi")),
        TurnFinished(stop_reason="end_turn", text="hi"),
    )


def test_every_attempt_sends_the_model_the_same_request() -> None:
    agent, model, _ = agent_with(down(), down(), reply("hi"))

    agent.send("hello")

    assert len(model.requests) == 3
    assert model.requests[0] == model.requests[1] == model.requests[2]


def test_retries_are_not_steps() -> None:
    agent, _, _ = agent_with(down(), down(), reply("hi"), max_steps=1)

    result = agent.send("hello")

    assert (result.text, result.stop_reason) == ("hi", "end_turn")


def test_a_later_step_is_retried_under_its_own_number() -> None:
    agent, _, _ = agent_with(ASK_MUL, down(), reply("6"))

    agent.send("2x3?")

    assert turn_events(agent)[1:-1] == (
        ModelCallStarted(1),
        ModelCallFinished(1, ASK_MUL),
        ToolCallStarted(MUL),
        ToolCallFinished(R_MUL),
        ModelCallStarted(2),
        ModelCallFailed(2, "ModelError", "503 overloaded", 503, retryable=True),
        ModelCallStarted(2),
        ModelCallFinished(2, reply("6")),
    )


def test_without_a_retry_after_the_agent_backs_off() -> None:
    policy = RetryPolicy(max_attempts=4, base_delay=1.0, max_delay=30.0)
    agent, _, waits = agent_with(down(), down(), reply("hi"), policy=policy)

    agent.send("hello")

    assert len(waits) == 2
    assert 0 <= waits[0] <= 1.0
    assert 0 <= waits[1] <= 2.0


def test_a_failure_that_is_not_retryable_fails_the_turn_at_once() -> None:
    agent, model, waits = agent_with(BAD_KEY, reply("never"))

    with pytest.raises(ModelError, match="401"):
        agent.send("hello")

    assert len(model.requests) == 1
    assert waits == []
    assert turn_events(agent)[-1] == TurnFailed("ModelError", "401 invalid key")


def test_an_exception_that_is_not_a_model_error_is_never_retried() -> None:
    agent, model, waits = agent_with(RuntimeError("bug in the provider"), reply("never"))

    with pytest.raises(RuntimeError):
        agent.send("hello")

    assert len(model.requests) == 1
    assert waits == []


def test_after_max_attempts_the_last_error_fails_the_turn() -> None:
    policy = RetryPolicy(max_attempts=3)
    agent, model, waits = agent_with(
        down("first"), down("second"), down("third"), reply("never"), policy=policy
    )

    with pytest.raises(ModelError, match="third"):
        agent.send("hello")

    assert len(model.requests) == 3
    assert len(waits) == 2  # no wait after the last attempt
    assert turn_events(agent)[-1] == TurnFailed("ModelError", "third")


def test_a_retry_after_above_the_cap_fails_the_turn_without_waiting() -> None:
    agent, model, waits = agent_with(
        rate_limited(1200.0), reply("never"), policy=RetryPolicy(max_delay=30)
    )

    with pytest.raises(ModelError):
        agent.send("hello")

    assert len(model.requests) == 1
    assert waits == []


def test_the_failure_is_recorded_before_waiting() -> None:
    """If the process dies during the wait, the log already says what happened."""
    seen: list[Event] = []  # the log's last event at the moment the agent sleeps
    agent = Agent(
        ScriptedModel([down(), reply("hi")]),
        sleep=lambda seconds: seen.append(agent.log.events[-1]),
    )

    agent.send("hello")

    assert seen == [ModelCallFailed(1, "ModelError", "503 overloaded", 503, retryable=True)]


# --- surviving a crash, and replay --------------------------------------------------


def test_a_turn_killed_while_waiting_to_retry_is_resumed_with_the_model_call() -> None:
    killed_while_waiting: list[Event] = [
        SessionStarted(None, ("multiply",), 10),
        TurnStarted(UserMessage("hello")),
        ModelCallStarted(1),
        ModelCallFailed(1, "ModelError", "503 overloaded", 503, retryable=True),
    ]
    log = EventLog()
    for event in killed_while_waiting:
        log.append(event)
    agent, model, _ = agent_with(reply("hi"), log=log)

    result = agent.resume()

    assert result.text == "hi"
    assert model.requests[0].messages == (UserMessage("hello"),)
    assert agent.log.events[-3:] == (
        ModelCallStarted(1),
        ModelCallFinished(1, reply("hi")),
        TurnFinished(stop_reason="end_turn", text="hi"),
    )


def test_replay_retries_the_same_way() -> None:
    original, _, _ = agent_with(rate_limited(2.0), down(), reply("hi"))
    original.send("hello")
    events = original.log.events

    waits: list[float] = []
    replayed = Agent(replay_model(events), tools=[MULTIPLY], sleep=waits.append)
    for text in recorded_inputs(events):
        replayed.send(text)

    assert replayed.log.events == events
    assert waits[0] == 2.0
