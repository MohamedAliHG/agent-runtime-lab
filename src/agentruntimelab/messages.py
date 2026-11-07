"""Provider-neutral message types"""

from dataclasses import dataclass
from typing import Literal

Role = Literal["user", "assistant"]

StopReason = Literal["end_turn", "max_tokens", "other"]


@dataclass(frozen=True)
class Message:
    """A message from a user or assistant."""

    role: Role
    content: str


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
    message: Message
    usage: Usage
    stop_reason: StopReason
