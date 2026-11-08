"""The harness: the statful part that derives a stateless model"""

from agentruntimelab.messages import AssistantMessage, Message, Usage, UserMessage
from agentruntimelab.model import ModelProvider


class Agent:
    """Owns one conversation and resends it to the model on every turn."""

    def __init__(self, model: ModelProvider, system_prompt: str | None = None) -> None:
        self._model = model
        self._system_prompt = system_prompt
        self._history: list[Message] = []
        self._total_usage = Usage()

    @property
    def history(self) -> tuple[Message, ...]:
        """The conversation history."""
        return tuple(self._history)

    @property
    def total_usage(self) -> Usage:
        """The total usage of the model."""
        return self._total_usage

    def send(self, text: str) -> AssistantMessage:
        user_message = UserMessage(content=text)
        candidate = [*self._history, user_message]
        response = self._model.complete(self._system_prompt, candidate)
        self._history.append(user_message)
        self._history.append(response.message)
        self._total_usage += response.usage
        return response.message
