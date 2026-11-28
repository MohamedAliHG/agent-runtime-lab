"""Memory: facts kept across sessions, written and read by the model with tools.

The store is an append-only record of what was remembered and forgotten; what is
believed now is its fold. With a file, it outlives the process.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from agentruntimelab.tools import Tool, ToolSpec

SCHEMA_VERSION = 1
MAX_RECALLED = 20  # a recall must not flood the context it exists to spare


@dataclass(frozen=True)
class Memory:
    id: str  # "m1", "m2", ...: never reused, even after a forget
    text: str


class MemoryStore:
    """What is believed across sessions. Every change is a record, and records are kept."""

    def __init__(self) -> None:
        self._memories: dict[str, Memory] = {}  # in the order they were written
        self._written = 0
        self._path: Path | None = None

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """A store kept in a JSON-lines file: read it now, and add a line per change."""
        store = cls()
        path = Path(path)
        if path.exists():
            for number, line in enumerate(path.read_text().splitlines(), 1):
                try:
                    store._apply(_decode(line))
                except ValueError as exc:
                    raise ValueError(f"{path}, line {number}: {exc}") from exc
        store._path = path
        return store

    @property
    def memories(self) -> list[Memory]:
        return list(self._memories.values())

    def remember(self, text: str) -> Memory:
        """Keep a fact. The same fact again returns the same memory: safe to run twice."""
        text = text.strip()
        if not text:
            raise ValueError("a memory needs some text")
        for memory in self._memories.values():
            if memory.text == text:
                return memory
        id = f"m{self._written + 1}"
        self._record({"type": "MemoryWritten", "id": id, "text": text})
        return self._memories[id]

    def forget(self, id: str) -> None:
        if id not in self._memories:
            raise LookupError(f"no memory {id!r}")
        self._record({"type": "MemoryForgotten", "id": id})

    def recall(self, query: str) -> list[Memory]:
        """Memories sharing words with the query, most shared first; all of them for ''."""
        words = _words(query)
        if not words:
            return self.memories[:MAX_RECALLED]
        scored = [(len(words & _words(m.text)), m) for m in self._memories.values()]
        ranked = sorted(scored, key=lambda pair: -pair[0])  # stable: older first on ties
        return [memory for shared, memory in ranked if shared > 0][:MAX_RECALLED]

    def _record(self, record: dict[str, str]) -> None:
        """Persist, then apply: what is believed is never ahead of what is written."""
        if self._path is not None:
            with self._path.open("a") as file:
                file.write(json.dumps({"v": SCHEMA_VERSION, **record}) + "\n")
                file.flush()
                os.fsync(file.fileno())
        self._apply(record)

    def _apply(self, record: dict[str, Any]) -> None:
        match record:
            case {"type": "MemoryWritten", "id": str(id), "text": str(text)}:
                self._memories[id] = Memory(id, text)
                self._written += 1
            case {"type": "MemoryForgotten", "id": str(id)} if id in self._memories:
                del self._memories[id]
            case _:
                raise ValueError(f"not a memory record: {record!r}")


def _decode(line: str) -> dict[str, Any]:
    record = json.loads(line)  # json.JSONDecodeError is a ValueError
    if not isinstance(record, dict) or record.get("v") != SCHEMA_VERSION:
        raise ValueError(f"not a version {SCHEMA_VERSION} memory record: {line!r}")
    return record


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def memory_tools(store: MemoryStore) -> list[Tool]:
    """remember, recall and forget: memory the model keeps for itself."""

    def remember(text: str) -> str:
        return f"Remembered as {store.remember(text).id}."

    def recall(query: str = "") -> str:
        found = store.recall(query)
        if not found:
            return "No memories match."
        return "\n".join(f"{memory.id}: {memory.text}" for memory in found)

    def forget(id: str) -> str:
        store.forget(id)
        return f"Forgot {id}."

    return [
        Tool(
            ToolSpec(
                "remember",
                "Save one fact for future sessions, which start knowing nothing else.",
                _parameters(text="The fact, complete enough to be understood alone."),
            ),
            remember,
            idempotent=True,
        ),
        Tool(
            ToolSpec(
                "recall",
                "Search the facts earlier sessions saved. Look here before you guess.",
                {"type": "object", "properties": {"query": _string("Words to look for.")}},
            ),
            recall,
            idempotent=True,
        ),
        Tool(
            ToolSpec(
                "forget",
                "Delete a saved fact that is wrong or out of date.",
                _parameters(id="The fact's id, e.g. m3."),
            ),
            forget,
            idempotent=True,
        ),
    ]


def _string(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


def _parameters(**required: str) -> dict[str, Any]:
    properties = {name: _string(description) for name, description in required.items()}
    return {"type": "object", "properties": properties, "required": list(required)}
