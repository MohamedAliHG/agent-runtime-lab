"""Events: immutable facts about what happened during a run, kept in an append-only log"""

from dataclasses import dataclass
from datetime import datetime

from agentruntimelab.memory import Memory
from agentruntimelab.messages import (
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    TurnStopReason,
    Usage,
    UserMessage,
)


@dataclass(frozen=True)
class SessionStarted:
    """The configuration the session runs under. Always the first event of a log"""

    system_prompt: str | None
    tool_names: tuple[str, ...]
    max_steps: int


@dataclass(frozen=True)
class MemoryLoaded:
    """What earlier sessions saved, as this session is shown it: a snapshot at its start."""

    memories: tuple[Memory, ...]


@dataclass(frozen=True)
class TurnStarted:
    message: UserMessage


@dataclass(frozen=True)
class ModelCallStarted:
    step: int


@dataclass(frozen=True)
class ModelCallFinished:
    step: int
    response: ModelResponse


@dataclass(frozen=True)
class ModelCallFailed:
    step: int
    error_type: str
    message: str
    status_code: int | None = None
    retryable: bool = False
    retry_after: float | None = None


@dataclass(frozen=True)
class ToolCallStarted:
    call: ToolCall


@dataclass(frozen=True)
class ToolCallFinished:
    result: ToolResultMessage


@dataclass(frozen=True)
class ToolCallDenied:
    """The harness refused a call: the tool never ran, and the model is told why."""

    call: ToolCall
    reason: str


@dataclass(frozen=True)
class ToolCallApproved:
    """A person approved a call the policy asked about: an answer that can't be recomputed."""

    call: ToolCall


@dataclass(frozen=True)
class CompactionStarted:
    """The harness asks for a summary of history[:through]: recorded before the call."""

    through: int


@dataclass(frozen=True)
class ContextCompacted:
    """A summary of history[:through], written by a model call: it can't be recomputed."""

    through: int
    summary: str
    usage: Usage


@dataclass(frozen=True)
class CompactionFailed:
    """The summary call failed (or wrote nothing): nothing was summarized."""

    through: int
    error_type: str
    message: str
    status_code: int | None = None
    retryable: bool = False
    retry_after: float | None = None


@dataclass(frozen=True)
class TurnResumed:
    """A new process took over the open turn: whatever follows, it did"""


@dataclass(frozen=True)
class TurnFinished:
    stop_reason: TurnStopReason
    text: str


@dataclass(frozen=True)
class TurnFailed:
    error_type: str
    message: str


Event = (
    SessionStarted
    | TurnStarted
    | ModelCallStarted
    | ModelCallFinished
    | ModelCallFailed
    | ToolCallStarted
    | ToolCallFinished
    | TurnFinished
    | TurnFailed
    | TurnResumed
    | ToolCallDenied
    | ToolCallApproved
    | CompactionStarted
    | ContextCompacted
    | CompactionFailed
    | MemoryLoaded
)


@dataclass(frozen=True)
class LoggedEvent:
    """An event as recoreded: its position in the log and when it was recorded"""

    seq: int
    timestamp: datetime
    event: Event
