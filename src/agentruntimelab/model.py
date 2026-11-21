"""The model boundary"""

import random
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from agentruntimelab.messages import Message, ModelResponse
from agentruntimelab.tools import ToolSpec


class ModelError(Exception):
    """An error raised by a model.

    retryable: the provider believes the same request may succeed later (rate
    limit, server error, network). retry_after: the seconds the server asked us to
    wait, if it said.
    """

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass(frozen=True)
class RetryPolicy:
    """When to make a failed model call again, and how long to wait first."""

    max_attempts: int = 4  # attempts in all: 1 means never retry
    base_delay: float = 1.0  # seconds: the first backoff bound, doubled each attempt
    max_delay: float = 30.0  # seconds: the longest wait, and the longest Retry-After we accept

    def delay(self, error: ModelError, attempt: int) -> float | None:
        """Seconds to wait after failed attempt number `attempt`, or None to give up."""
        if not error.retryable or attempt >= self.max_attempts:
            return None
        if error.retry_after is not None:
            return error.retry_after if error.retry_after <= self.max_delay else None
        return random.uniform(0, min(self.max_delay, self.base_delay * 2 ** (attempt - 1)))


DEFAULT_RETRY = RetryPolicy()


class ModelProvider(ABC):
    """A stateless function from (system prompt, messages) to a response.

    Implementations must not keep conversation state between calls: everything
    the model should know is in the arguments.
    """

    @abstractmethod
    def complete(
        self, system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()
    ) -> ModelResponse:
        """Complete a conversation with the model."""


@dataclass(frozen=True)
class ModelRequest:
    """A request to a model."""

    system: str | None
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...] = ()


class ScriptedModel(ModelProvider):
    def __init__(self, script: Iterable[ModelResponse | Exception]) -> None:
        self._script = list(script)
        self.requests: list[ModelRequest] = []

    def complete(
        self, system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()
    ) -> ModelResponse:
        self.requests.append(ModelRequest(system, tuple(messages), tuple(tools)))

        if not self._script:
            raise RuntimeError("ScriptedModel has no more responses to return.")

        response = self._script.pop(0)
        if isinstance(response, Exception):
            raise response
        return response
