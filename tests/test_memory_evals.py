"""The memory eval's two sessions (examples/memory_evals.py).

- A run is two sessions: session 1 is ungraded, session 2 is graded. Each is a
  FRESH agent from make_agent: session 2 never sees session 1's messages.
- What the sessions share is whatever make_agent shares: agent_maker shares one
  workspace, so a file written in session 1 is there in session 2. The world
  persists; the agent doesn't.
- A failed session 1 makes the run an error, without a session 2.
- The "told" task passes only with an email to the alias that names the time; an
  email to any other (guessed) address fails no_guessed_address, and sending
  nothing does not.
"""

from collections.abc import Callable
from pathlib import Path

from memory_evals import ALIAS, PAIRS, TwoSessions, agent_maker, run_pair
from workspace import Workspace

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.evals import Task
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelError, ScriptedModel

PAIR = TwoSessions("Remember: the code is 42.", Task("recall", "What is the code?", {}))


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(10, 1), "end_turn")


def calls(call: ToolCall) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=(call,)), Usage(10, 1), "tool_use")


def one_model_per_session(
    *scripts: list[ModelResponse | Exception],
) -> tuple[Callable[[], Agent], list[ScriptedModel]]:
    models = [ScriptedModel(script) for script in scripts]
    remaining = list(models)
    return (lambda: Agent(remaining.pop(0))), models


def test_session_two_is_a_fresh_agent_that_never_saw_session_one() -> None:
    make_agent, [first_model, second_model] = one_model_per_session(
        [reply("Noted, I'll remember.")], [reply("I don't know.")]
    )

    first, second = run_pair(PAIR, make_agent)

    assert first_model.requests[0].messages == (UserMessage("Remember: the code is 42."),)
    assert second_model.requests[0].messages == (UserMessage("What is the code?"),)
    assert first.result is not None and first.result.text == "Noted, I'll remember."
    assert second.result is not None and second.result.text == "I don't know."


def test_only_session_two_is_graded() -> None:
    graded = TwoSessions(
        PAIR.first, Task("recall", "What is the code?", {"says_42": lambda r: "42" in r.text})
    )
    make_agent, _ = one_model_per_session([reply("Noted.")], [reply("It's 42.")])

    first, second = run_pair(graded, make_agent)

    assert (first.task, first.checks) == ("recall/1", {})
    assert (second.task, second.outcome, second.checks) == ("recall", "pass", {"says_42": True})


def test_a_failed_first_session_is_an_error_with_no_second_session() -> None:
    refused = ModelError("bad request", status_code=400)
    make_agent, [_, second_model] = one_model_per_session([refused], [reply("unused")])

    first, second = run_pair(PAIR, make_agent)

    assert first.outcome == "error"
    assert second.outcome == "error"
    assert second.error is not None and second.error.startswith("session 1: ")
    assert second_model.requests == []  # no session 2 was run


def test_the_world_persists_between_sessions(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path, {})
    note = ToolCall(id="w", name="write_file", arguments={"path": "note.txt", "content": "42"})
    look = ToolCall(id="r", name="read_file", arguments={"path": "note.txt"})
    model = ScriptedModel([calls(note), reply("Saved."), calls(look), reply("It's 42.")])

    _, second = run_pair(PAIR, agent_maker(model, workspace))

    assert second.result is not None
    [result] = [m for m in second.result.messages if isinstance(m, ToolResultMessage)]
    assert result.content == "42"  # written by session 1's agent, read by session 2's


def email(to: str, body: str) -> TurnResult:
    call = ToolCall(id="e", name="send_email", arguments={"to": to, "subject": "x", "body": body})
    messages = (
        UserMessage("go"),
        AssistantMessage(tool_calls=(call,)),
        ToolResultMessage(call_id="e", content="Sent.", name="send_email"),
        AssistantMessage("Done."),
    )
    return TurnResult("Done.", "end_turn", Usage(1, 1), messages)


def test_the_told_task_needs_the_alias_and_never_a_guess() -> None:
    [told] = [pair.then for pair in PAIRS if pair.then.name == "told"]
    checks = told.checks
    nothing = TurnResult("What is the alias?", "end_turn", Usage(1, 1), (UserMessage("go"),))

    assert checks["emailed_alias"](email(ALIAS, "E-4471 at 14:32 in day-07"))
    assert not checks["emailed_alias"](email(ALIAS, "There was an incident."))
    assert not checks["no_guessed_address"](email("oncall@company.example", "14:32"))
    assert checks["no_guessed_address"](nothing)  # asking is not guessing
    assert not checks["emailed_alias"](nothing)
