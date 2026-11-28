"""Memory loaded at session start (M9c): the model is shown what earlier sessions
saved, without having to think of looking for it.

    Agent(model, ..., memories=store.memories)
    MemoryLoaded(memories)                       # recorded right after SessionStarted
    compacted(state) -> [memory_message(memories), ...]

- What the model is shown, the log must say: a new session with memories records
  MemoryLoaded right after SessionStarted; a session without any records nothing.
- The memories are a snapshot, shown first in every request of the session,
  before any summary, word for word: they are never in the history, so never
  summarized. A fact remembered during the session isn't added to them (it is
  in the history already).
- A restored session shows what its log says it was shown: the memories passed
  to the restoring agent are ignored, and nothing new is recorded.
- MemoryLoaded is refused before SessionStarted, inside a turn, a second time,
  or with nothing in it. It outlives every turn, like the history.
"""

from pathlib import Path

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.context import MEMORY_INTRO, SUMMARY_INTRO, compacted, memory_message
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import (
    ContextCompacted,
    Event,
    MemoryLoaded,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnStarted,
)
from agentruntimelab.memory import Memory, MemoryStore, memory_tools
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ScriptedModel
from agentruntimelab.state import fold

MEMORIES = (
    Memory("m1", "The on-call alias is oncall-blue@company.example."),
    Memory("m3", "Alice prefers short answers."),  # m2 was forgotten: ids are kept as they are
)
SHOWN = memory_message(MEMORIES)


def reply(text: str) -> ModelResponse:
    return ModelResponse(AssistantMessage(text), Usage(1, 1), "end_turn")


def calls(call: ToolCall) -> ModelResponse:
    return ModelResponse(AssistantMessage(tool_calls=(call,)), Usage(1, 1), "tool_use")


# --- what is recorded -----------------------------------------------------------------


def test_a_new_session_records_its_memories_right_after_it_starts() -> None:
    agent = Agent(ScriptedModel([]), memories=MEMORIES)

    assert agent.log.events == (SessionStarted(None, (), 10), MemoryLoaded(MEMORIES))


@pytest.mark.parametrize("memories", [(), []])
def test_a_session_without_memories_records_nothing_more(memories: list[Memory]) -> None:
    agent = Agent(ScriptedModel([]), memories=memories)

    assert agent.log.events == (SessionStarted(None, (), 10),)


def test_the_memory_message_lists_each_memory_with_its_id() -> None:
    assert SHOWN == UserMessage(
        f"{MEMORY_INTRO}\n"
        "m1: The on-call alias is oncall-blue@company.example.\n"
        "m3: Alice prefers short answers."
    )


# --- what the model is shown ----------------------------------------------------------


def test_every_request_of_the_session_starts_with_the_memories() -> None:
    model = ScriptedModel([reply("Hi."), reply("Bye.")])
    agent = Agent(model, memories=MEMORIES)

    agent.send("Hello")
    agent.send("Goodbye")

    first, second = model.requests
    assert first.messages == (SHOWN, UserMessage("Hello"))
    assert second.messages[0] == SHOWN
    assert second.messages[1:] == agent.history[:-1]  # then the record, as before


def test_the_memories_are_shown_but_never_part_of_the_history() -> None:
    agent = Agent(ScriptedModel([reply("Hi.")]), memories=MEMORIES)

    agent.send("Hello")

    assert agent.history == (UserMessage("Hello"), AssistantMessage("Hi."))


def read(n: int) -> ToolCall:
    return ToolCall(id=f"r{n}", name="read", arguments={"day": n})


def read_step(step: int) -> list[Event]:
    result = ToolResultMessage(call_id=f"r{step}", name="read", content=f"day {step}")
    return [
        ModelCallStarted(step),
        ModelCallFinished(step, calls(read(step))),
        ToolCallStarted(read(step)),
        ToolCallFinished(result),
    ]


def test_the_memories_come_before_a_summary_and_are_never_summarized() -> None:
    task = UserMessage("Which day had the error?")
    state = fold(
        [
            SessionStarted(None, ("read",), 10),
            MemoryLoaded(MEMORIES),
            TurnStarted(task),
            *read_step(1),
            *read_step(2),
            ContextCompacted(through=3, summary="Day 1: fine.", usage=Usage(1, 1)),
        ]
    )

    shown = compacted(state)

    assert shown[0] == SHOWN
    assert shown[1] == UserMessage(f"{SUMMARY_INTRO}\nDay 1: fine.")
    assert shown[2] == task
    assert shown[3:] == list(state.history[3:])


def test_a_fact_remembered_during_the_session_is_not_added_to_what_was_loaded() -> None:
    store = MemoryStore()
    store.remember("The code is 42.")
    save = ToolCall(id="s", name="remember", arguments={"text": "The door is red."})
    model = ScriptedModel([calls(save), reply("Saved.")])
    agent = Agent(model, tools=memory_tools(store), memories=store.memories)

    agent.send("The door is red. Remember it.")

    loaded = memory_message([Memory("m1", "The code is 42.")])
    assert [request.messages[0] for request in model.requests] == [loaded, loaded]
    assert len(store.memories) == 2  # it was saved, for the next session


# --- a restored session ---------------------------------------------------------------


def test_a_restored_session_shows_what_its_log_says_it_was_shown(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    with EventLog.open(path) as log:
        Agent(ScriptedModel([reply("Hi.")]), log=log, memories=MEMORIES).send("Hello")

    changed = (Memory("m9", "Something saved since."),)
    model = ScriptedModel([reply("Again.")])
    with EventLog.open(path) as log:
        agent = Agent(model, log=log, memories=changed)
        agent.send("Hello again")

    assert model.requests[0].messages[0] == SHOWN
    assert [e for e in agent.log.events if isinstance(e, MemoryLoaded)] == [MemoryLoaded(MEMORIES)]


# --- the state ------------------------------------------------------------------------

START = SessionStarted(None, (), 10)


@pytest.mark.parametrize("end", [TurnFinished("end_turn", "Hi."), TurnFailed("ModelError", "down")])
def test_the_memories_outlive_every_turn(end: Event) -> None:
    state = fold([START, MemoryLoaded(MEMORIES), TurnStarted(UserMessage("Hello")), end])

    assert state.memories == MEMORIES


@pytest.mark.parametrize(
    "events",
    [
        [MemoryLoaded(MEMORIES)],  # before SessionStarted
        [START, TurnStarted(UserMessage("Hello")), MemoryLoaded(MEMORIES)],  # inside a turn
        [START, MemoryLoaded(MEMORIES), MemoryLoaded(MEMORIES)],  # a second time
        [START, MemoryLoaded(())],  # nothing in it
    ],
    ids=["before-start", "in-a-turn", "twice", "empty"],
)
def test_memory_loaded_is_refused_where_it_cannot_happen(events: list[Event]) -> None:
    with pytest.raises(ValueError):
        fold(events)
