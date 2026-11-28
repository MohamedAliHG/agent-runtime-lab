"""Memory contract: facts that outlive a session, kept as records.

    store = MemoryStore()                 # in memory; MemoryStore.open(path) keeps a file
    store.remember("text") -> Memory      # m1, m2, ...: ids are never reused
    store.forget("m1")                    # LookupError for an unknown id
    store.recall("words") -> [Memory]     # sharing more words first; all for ""
    memory_tools(store) -> remember / recall / forget

- Remembering the same text again returns the same memory and records nothing:
  remember is idempotent, so resume may run it again (M4).
- The file is append-only, one versioned JSON line per change. Forgetting is a
  line too: what was once believed stays in the file.
- Opening a file rebuilds exactly what was believed, and ids go on from there.
- A line that isn't a memory record is refused, naming the line (as M4 refuses a
  corrupt log): a store that silently skips lines would forget without a record.
- recall matches words, ignoring case and punctuation, at most MAX_RECALLED.
- Two agents sharing a store share what was remembered: memory outlives the agent.
"""

import json
from pathlib import Path

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.memory import MAX_RECALLED, Memory, MemoryStore, memory_tools
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
)
from agentruntimelab.model import ScriptedModel
from agentruntimelab.tools import execute_tool_call

ALIAS = "Our on-call alias is oncall-blue@company.example."

# --- the store ------------------------------------------------------------------------


def test_remembered_facts_get_ids_in_order() -> None:
    store = MemoryStore()

    first, second = store.remember(ALIAS), store.remember("The incident was on day 7.")

    assert (first, second) == (Memory("m1", ALIAS), Memory("m2", "The incident was on day 7."))
    assert store.memories == [first, second]


def test_the_same_fact_again_is_the_same_memory() -> None:
    store = MemoryStore()

    first = store.remember(ALIAS)
    again = store.remember(f"  {ALIAS}\n")  # surrounding whitespace doesn't make a new fact

    assert again == first
    assert store.memories == [first]


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_an_empty_fact_is_refused(text: str) -> None:
    store = MemoryStore()

    with pytest.raises(ValueError):
        store.remember(text)
    assert store.memories == []


def test_a_forgotten_fact_is_gone_and_its_id_is_never_reused() -> None:
    store = MemoryStore()
    store.remember("one")
    store.remember("two")

    store.forget("m2")
    third = store.remember("three")

    assert store.memories == [Memory("m1", "one"), Memory("m3", "three")]
    assert third.id == "m3"


def test_forgetting_an_unknown_id_is_refused() -> None:
    store = MemoryStore()
    store.remember("one")

    with pytest.raises(LookupError):
        store.forget("m9")
    assert store.memories == [Memory("m1", "one")]


def test_recall_ranks_by_shared_words_ignoring_case_and_punctuation() -> None:
    store = MemoryStore()
    store.remember("The deploy server is build-3.")
    store.remember(ALIAS)
    store.remember("Alice prefers short answers.")

    found = store.recall("what is the ON-CALL alias?")

    assert [m.id for m in found] == ["m2", "m1"]  # 4 shared words, then 2 ("the", "is")
    assert [m.id for m in store.recall("ALICE")] == ["m3"]  # only a match if case is ignored


def test_recall_finds_nothing_without_a_shared_word() -> None:
    store = MemoryStore()
    store.remember(ALIAS)

    assert store.recall("weather tomorrow") == []


def test_an_empty_query_recalls_everything_up_to_the_cap() -> None:
    store = MemoryStore()
    for n in range(MAX_RECALLED + 5):
        store.remember(f"fact {n}")

    assert [m.text for m in store.recall("")] == [f"fact {n}" for n in range(MAX_RECALLED)]
    assert len(store.recall("fact")) == MAX_RECALLED


# --- the file -------------------------------------------------------------------------


def test_a_reopened_store_believes_the_same_and_goes_on_numbering(tmp_path: Path) -> None:
    path = tmp_path / "memory.jsonl"
    store = MemoryStore.open(path)
    store.remember("one")
    store.remember("two")
    store.forget("m1")

    reopened = MemoryStore.open(path)
    third = reopened.remember("three")

    assert reopened.memories == [Memory("m2", "two"), Memory("m3", "three")]
    assert third.id == "m3"


def test_the_file_keeps_every_change_as_a_versioned_line(tmp_path: Path) -> None:
    path = tmp_path / "memory.jsonl"
    store = MemoryStore.open(path)
    store.remember("one")
    store.remember("one")  # the same fact: nothing new to record
    store.forget("m1")

    lines = [json.loads(line) for line in path.read_text().splitlines()]

    assert lines == [
        {"v": 1, "type": "MemoryWritten", "id": "m1", "text": "one"},
        {"v": 1, "type": "MemoryForgotten", "id": "m1"},
    ]


def test_a_store_that_does_not_exist_yet_is_empty(tmp_path: Path) -> None:
    assert MemoryStore.open(tmp_path / "new.jsonl").memories == []


def test_an_in_memory_store_writes_no_file(tmp_path: Path) -> None:
    MemoryStore().remember("one")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        '["a list"]',
        '{"v": 2, "type": "MemoryWritten", "id": "m1", "text": "one"}',
        '{"type": "MemoryWritten", "id": "m1", "text": "one"}',  # no version
        '{"v": 1, "type": "MemoryEdited", "id": "m1", "text": "one"}',
        '{"v": 1, "type": "MemoryWritten", "id": "m1"}',
        '{"v": 1, "type": "MemoryForgotten", "id": "m7"}',  # never written
    ],
)
def test_a_line_that_is_not_a_memory_record_is_refused(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "memory.jsonl"
    path.write_text('{"v": 1, "type": "MemoryWritten", "id": "m1", "text": "one"}\n' + bad + "\n")

    with pytest.raises(ValueError, match="line 2"):
        MemoryStore.open(path)


# --- the tools ------------------------------------------------------------------------


def call(store: MemoryStore, name: str, **arguments: object) -> ToolResultMessage:
    tools = {tool.spec.name: tool for tool in memory_tools(store)}
    return execute_tool_call(ToolCall(id="c", name=name, arguments=arguments), tools)


def test_the_tools_are_remember_recall_and_forget_all_safe_to_rerun() -> None:
    tools = memory_tools(MemoryStore())

    assert [t.spec.name for t in tools] == ["remember", "recall", "forget"]
    assert all(t.idempotent for t in tools)


def test_remember_says_the_id_and_recall_lists_ids_with_facts() -> None:
    store = MemoryStore()

    assert call(store, "remember", text=ALIAS).content == "Remembered as m1."
    call(store, "remember", text="The incident was on day 7.")

    assert call(store, "recall", query="alias").content == f"m1: {ALIAS}"
    assert call(store, "recall").content == f"m1: {ALIAS}\nm2: The incident was on day 7."


def test_recall_says_when_nothing_matches() -> None:
    assert call(MemoryStore(), "recall", query="weather").content == "No memories match."


def test_forget_confirms_and_an_unknown_id_is_an_error_result() -> None:
    store = MemoryStore()
    call(store, "remember", text="one")

    assert call(store, "forget", id="m1").content == "Forgot m1."
    unknown = call(store, "forget", id="m1")
    assert unknown.is_error
    assert "m1" in unknown.content
    assert store.memories == []


def test_an_empty_fact_is_an_error_result() -> None:
    assert call(MemoryStore(), "remember", text=" ").is_error


# --- memory outlives the agent --------------------------------------------------------


def test_a_fresh_agent_recalls_what_an_earlier_one_remembered() -> None:
    store = MemoryStore()
    save = ToolCall(id="s", name="remember", arguments={"text": ALIAS})
    look = ToolCall(id="l", name="recall", arguments={"query": "on-call alias"})

    def asks(c: ToolCall) -> ModelResponse:
        return ModelResponse(AssistantMessage(tool_calls=(c,)), Usage(1, 1), "tool_use")

    def says(text: str) -> ModelResponse:
        return ModelResponse(AssistantMessage(text), Usage(1, 1), "end_turn")

    Agent(ScriptedModel([asks(save), says("Noted.")]), tools=memory_tools(store)).send("x")
    later = Agent(ScriptedModel([asks(look), says("oncall-blue")]), tools=memory_tools(store))
    result = later.send("What is the alias?")

    [recalled] = [m for m in result.messages if isinstance(m, ToolResultMessage)]
    assert recalled.content == f"m1: {ALIAS}"
    assert later.history[0].content == "What is the alias?"  # nothing else was carried over
