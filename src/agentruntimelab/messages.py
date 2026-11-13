"""Provider-neutral message types"""

from dataclasses import dataclass
from typing import Any, Literal

StopReason = Literal["end_turn", "max_tokens", "tool_use", "other"]
TurnStopReason = Literal["end_turn", "max_tokens", "max_steps", "other"]


@dataclass(frozen=True)
class ToolCall:
    """A tool call from an assistant."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class UserMessage:
    """A message from a user."""

    content: str


@dataclass(frozen=True)
class AssistantMessage:
    """A message from an assistant."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ToolResultMessage:
    """The harness's answer to exactly one ToolCall."""

    call_id: str
    content: str
    name: str
    is_error: bool = False


Message = UserMessage | AssistantMessage | ToolResultMessage


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class ModelResponse:
    message: AssistantMessage
    usage: Usage
    stop_reason: StopReason
