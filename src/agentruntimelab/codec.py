"""Codec: one LoggedEvent <-> one line of JSON (the on-disk format of the event log).

Once written to disk, this format is a schema: renaming an event class or field
makes existing files unreadable. Bump SCHEMA_VERSION and keep reading old
versions when it has to change.
"""

import dataclasses
import json
from datetime import datetime
from typing import Any

from agentruntimelab.events import (
    CompactionFailed,
    CompactionStarted,
    ContextCompacted,
    Event,
    LoggedEvent,
    MemoryLoaded,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallApproved,
    ToolCallDenied,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnResumed,
    TurnStarted,
)
from agentruntimelab.memory import Memory
from agentruntimelab.messages import (
    AssistantMessage,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)

SCHEMA_VERSION = 1


def encode_entry(entry: LoggedEvent) -> str:
    """One line of JSON, without the trailing newline."""
    record = {
        "v": SCHEMA_VERSION,
        "seq": entry.seq,
        "timestamp": entry.timestamp.isoformat(),
        "type": type(entry.event).__name__,
        "data": dataclasses.asdict(entry.event),
    }
    return json.dumps(record, ensure_ascii=False)


def decode_entry(line: str) -> LoggedEvent:
    """Parse one line. Raises ValueError for anything that isn't a valid v1 entry."""
    try:
        record = json.loads(line)
        if record["v"] != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version {record['v']!r}")
        return LoggedEvent(
            seq=record["seq"],
            timestamp=datetime.fromisoformat(record["timestamp"]),
            event=_decode_event(record["type"], record["data"]),
        )
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid log line: {exc!r}") from exc


def _decode_event(kind: str, data: dict[str, Any]) -> Event:
    match kind:
        case "SessionStarted":
            return SessionStarted(**(data | {"tool_names": tuple(data["tool_names"])}))
        case "TurnStarted":
            return TurnStarted(UserMessage(**data["message"]))
        case "MemoryLoaded":
            return MemoryLoaded(tuple(Memory(**memory) for memory in data["memories"]))
        case "ModelCallStarted":
            return ModelCallStarted(**data)
        case "ModelCallFinished":
            return ModelCallFinished(step=data["step"], response=_decode_response(data["response"]))
        case "ModelCallFailed":
            return ModelCallFailed(**data)
        case "ToolCallStarted":
            return ToolCallStarted(ToolCall(**data["call"]))
        case "ToolCallFinished":
            return ToolCallFinished(ToolResultMessage(**data["result"]))
        case "ToolCallDenied":
            return ToolCallDenied(ToolCall(**data["call"]), data["reason"])
        case "ToolCallApproved":
            return ToolCallApproved(ToolCall(**data["call"]))
        case "CompactionStarted":
            return CompactionStarted(**data)
        case "ContextCompacted":
            return ContextCompacted(data["through"], data["summary"], Usage(**data["usage"]))
        case "CompactionFailed":
            return CompactionFailed(**data)
        case "TurnFinished":
            return TurnFinished(**data)
        case "TurnFailed":
            return TurnFailed(**data)
        case "TurnResumed":
            return TurnResumed(**data)
    raise ValueError(f"unknown event type {kind!r}")


def _decode_response(data: dict[str, Any]) -> ModelResponse:
    message = data["message"]
    return ModelResponse(
        message=AssistantMessage(
            content=message["content"],
            tool_calls=tuple(ToolCall(**call) for call in message["tool_calls"]),
        ),
        usage=Usage(**data["usage"]),
        stop_reason=data["stop_reason"],
    )
