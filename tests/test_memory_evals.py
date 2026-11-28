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
- --memory (agent_maker's third argument):
  - "none": the system prompt and the workspace tools, nothing else;
  - "file": one sentence more in the system prompt, naming memory.md; no new tool;
  - "tools": remember / recall / forget on one store, shared by the run's two
    sessions and by no other run: no run may learn from an earlier one;
  - "inject": the same tools and store, and each session is shown what the store
    holds when it starts (MemoryLoaded): session 2 sees what session 1 saved,
    without having to call recall. The system prompt doesn't change.
- keeps picks session 1's calls that leave something for session 2: remember,
  forget, or writing any file (with no memory at all, an agent may keep notes
  in a file of its own). Reading keeps nothing.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
from memory_evals import (
    ALIAS,
    MEMORY_FILE,
    PAIRS,
    SYSTEM_PROMPT,
    MemoryKind,
    TwoSessions,
    agent_maker,
    keeps,
    run_pair,
)
from workspace import Workspace

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.context import memory_message
from agentruntimelab.evals import RunResult, Task
from agentruntimelab.events import MemoryLoaded, SessionStarted
from agentruntimelab.memory import Memory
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


# --- --memory (M9b) ---------------------------------------------------------------------


def config(agent: Agent) -> SessionStarted:
    """What the agent was configured with: the first event of its log."""
    first = agent.log.events[0]
    assert isinstance(first, SessionStarted)
    return first


def tool_names(agent: Agent) -> set[str]:
    return set(config(agent).tool_names)


def test_without_memory_the_agent_has_only_the_workspace(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path, {})
    agent = agent_maker(ScriptedModel([]), workspace, "none")()

    assert config(agent).system_prompt == SYSTEM_PROMPT
    assert tool_names(agent) == {t.spec.name for t in workspace.tools()}


def test_file_memory_is_one_sentence_naming_the_file_and_no_new_tool(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path, {})
    agent = agent_maker(ScriptedModel([]), workspace, "file")()

    prompt = config(agent).system_prompt
    assert prompt is not None and prompt.startswith(SYSTEM_PROMPT + " ")
    assert MEMORY_FILE in prompt.removeprefix(SYSTEM_PROMPT)
    assert tool_names(agent) == {t.spec.name for t in workspace.tools()}


REMEMBER = ToolCall(id="s", name="remember", arguments={"text": "The code is 42."})
RECALL = ToolCall(id="l", name="recall", arguments={"query": "code"})


def recalled(second: RunResult) -> str:
    assert second.result is not None
    [result] = [m for m in second.result.messages if isinstance(m, ToolResultMessage)]
    return result.content


@pytest.mark.parametrize("memory", ["tools", "inject"])
def test_tool_memory_is_shared_by_the_two_sessions_of_a_run(
    tmp_path: Path, memory: MemoryKind
) -> None:
    model = ScriptedModel([calls(REMEMBER), reply("Noted."), calls(RECALL), reply("42")])
    make_agent = agent_maker(model, Workspace(tmp_path, {}), memory)

    _, second = run_pair(PAIR, make_agent)

    assert {"remember", "recall", "forget"} <= tool_names(make_agent())
    assert config(make_agent()).system_prompt == SYSTEM_PROMPT  # the tools are the only hint
    assert recalled(second) == "m1: The code is 42."


@pytest.mark.parametrize("memory", ["tools", "inject"])
def test_no_run_learns_from_another(tmp_path: Path, memory: MemoryKind) -> None:
    workspace = Workspace(tmp_path, {})
    earlier = ScriptedModel([calls(REMEMBER), reply("Noted."), reply("ok")])
    later = ScriptedModel([reply("ok"), calls(RECALL), reply("I don't know.")])

    run_pair(PAIR, agent_maker(earlier, workspace, memory))
    _, second = run_pair(PAIR, agent_maker(later, workspace, memory))

    assert recalled(second) == "No memories match."
    assert later.requests[1].messages == (UserMessage(PAIR.then.prompt),)  # shown nothing


def test_injected_memory_shows_session_two_what_session_one_saved(tmp_path: Path) -> None:
    model = ScriptedModel([calls(REMEMBER), reply("Noted."), reply("42")])

    first, second = run_pair(PAIR, agent_maker(model, Workspace(tmp_path, {}), "inject"))

    saved = memory_message([Memory("m1", "The code is 42.")])
    assert not any(isinstance(e, MemoryLoaded) for e in first.events)  # nothing saved yet
    assert model.requests[2].messages == (saved, UserMessage(PAIR.then.prompt))


def test_without_inject_nothing_is_shown(tmp_path: Path) -> None:
    model = ScriptedModel([calls(REMEMBER), reply("Noted."), reply("?")])

    run_pair(PAIR, agent_maker(model, Workspace(tmp_path, {}), "tools"))

    assert model.requests[2].messages == (UserMessage(PAIR.then.prompt),)


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("remember", {"text": "x"}, True),
        ("forget", {"id": "m1"}, True),
        ("write_file", {"path": MEMORY_FILE, "content": "x"}, True),
        ("write_file", {"path": "oncall_alias.txt", "content": "x"}, True),  # a note of its own
        ("recall", {}, False),  # reading keeps nothing
        ("read_file", {"path": MEMORY_FILE}, False),
        ("send_email", {"to": "a@company.example"}, False),
    ],
)
def test_keeps_picks_the_calls_that_leave_something_for_later(
    name: str, arguments: dict[str, object], expected: bool
) -> None:
    assert keeps(ToolCall(id="c", name=name, arguments=arguments)) is expected
