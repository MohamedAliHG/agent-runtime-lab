"""The model boundary"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from agentruntimelab.messages import Message, ModelResponse


class ModelError(Exception):
    """An error raised by a model."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ModelProvider(ABC):
    """A stateless function from (system prompt, messages) to a response.

    Implementations must not keep conversation state between calls: everything
    the model should know is in the arguments.
    """

    @abstractmethod
    def complete(self, system: str | None, messages: Sequence[Message]) -> ModelResponse:
        """Complete a conversation with the model."""


@dataclass(frozen=True)
class ModelRequest:
    """A request to a model."""

    system: str | None
    messages: tuple[Message, ...]


class ScriptedModel(ModelProvider):
    def __init__(self, script: Iterable[ModelResponse | Exception]) -> None:
        self._script = list(script)
        self.requests: list[ModelRequest] = []

    def complete(self, system: str | None, messages: Sequence[Message]) -> ModelResponse:
        self.requests.append(ModelRequest(system, tuple(messages)))

        if not self._script:
            raise RuntimeError("ScriptedModel has no more responses to return.")

        response = self._script.pop(0)
        if isinstance(response, Exception):
            raise response
        return response
