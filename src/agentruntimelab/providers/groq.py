"""Groq adapter"""

from collections.abc import Sequence

import httpx

from agentruntimelab.messages import (
    AssistantMessage,
    Message,
    ModelResponse,
    StopReason,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelError, ModelProvider
from agentruntimelab.tools import ToolSpec

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

_STOP_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "length": "max_tokens",
}


class GroqProvider(ModelProvider):
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        max_tokens: int = 1024,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {self.api_key}"}
        self._client = client if client is not None else httpx.Client()

    def complete(
        self, system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()
    ) -> ModelResponse:
        if tools:
            raise NotImplementedError("GroqProvider cannot send tools yet")
        payload = {
            "model": self.model,
            "messages": _to_groq_messages(system, messages),
            "max_completion_tokens": self.max_tokens,
        }
        try:
            response = self._client.post(
                GROQ_CHAT_URL,
                json=payload,
                headers=self._headers,
                timeout=self.timeout,
            )
        except httpx.RequestError as exc:
            raise ModelError(f"Groq request failed: {exc}") from exc
        if not response.is_success:
            raise ModelError(
                f"Groq returned HTTP {response.status_code}: {_error_detail(response)}",
                status_code=response.status_code,
            )
        return _parse_response(response)


def _to_groq_messages(system: str | None, messages: Sequence[Message]) -> list[dict[str, str]]:
    wire = []
    if system is not None:
        wire.append({"role": "system", "content": system})
    wire.extend(_to_groq_message(msg) for msg in messages)
    return wire


def _to_groq_message(msg: Message) -> dict[str, str]:
    match msg:
        case UserMessage(content=content):
            return {"role": "user", "content": content}
        case AssistantMessage(content=content, tool_calls=()):
            return {"role": "assistant", "content": content}
        case _:
            raise NotImplementedError(f"GroqProvider cannot send {type(msg).__name__} yet")


def _parse_response(response: httpx.Response) -> ModelResponse:
    try:
        body = response.json()
        choice = body["choices"][0]
        usage = body["usage"]
        return ModelResponse(
            message=AssistantMessage(choice["message"]["content"] or ""),
            usage=Usage(usage["prompt_tokens"], usage["completion_tokens"]),
            stop_reason=_STOP_REASONS.get(choice["finish_reason"], "other"),
        )
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise ModelError(f"Invalid Groq response: {exc}") from exc


def _error_detail(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (KeyError, ValueError, TypeError):
        return response.text[:200]
