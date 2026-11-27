"""Groq adapter"""

import json
from collections.abc import Sequence
from typing import Any

import httpx

from agentruntimelab.messages import (
    AssistantMessage,
    Message,
    ModelResponse,
    StopReason,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelError, ModelProvider
from agentruntimelab.tools import ToolSpec

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# The model generated output Groq couldn't use: an invalid tool call (bad JSON, a tool
# not offered...) or text it couldn't parse. Not in Groq's docs, but in the bodies it
# sends; sampling again may well succeed.
MODEL_GENERATION_FAILED = frozenset({"tool_use_failed", "output_parse_failed"})

_STOP_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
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
        payload = {
            "model": self.model,
            "messages": _to_groq_messages(system, messages),
            "max_completion_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = [_to_groq_tool(spec) for spec in tools]
        try:
            response = self._client.post(
                GROQ_CHAT_URL,
                json=payload,
                headers=self._headers,
                timeout=self.timeout,
            )
        except httpx.RequestError as exc:
            retryable = isinstance(exc, httpx.TimeoutException | httpx.NetworkError)
            raise ModelError(f"Groq request failed: {exc}", retryable=retryable) from exc
        if not response.is_success:
            status = response.status_code
            code = _error_code(response)
            raise ModelError(
                f"Groq returned HTTP {status}{f' ({code})' if code else ''}: "
                f"{_error_detail(response)}",
                status_code=status,
                retryable=status == 429 or status >= 500 or code in MODEL_GENERATION_FAILED,
                retry_after=_retry_after(response),
            )
        return _parse_response(response)


def _to_groq_messages(system: str | None, messages: Sequence[Message]) -> list[dict[str, str]]:
    wire = []
    if system is not None:
        wire.append({"role": "system", "content": system})
    wire.extend(_to_groq_message(msg) for msg in messages)
    return wire


def _to_groq_message(msg: Message) -> dict[str, Any]:
    match msg:
        case UserMessage(content=content):
            return {"role": "user", "content": content}
        case AssistantMessage(content=content, tool_calls=()):
            return {"role": "assistant", "content": content}
        case AssistantMessage(content=content, tool_calls=tool_calls):
            return {
                "role": "assistant",
                "content": content,
                "tool_calls": [_to_groq_tool_call(call) for call in tool_calls],
            }
        case ToolResultMessage(call_id=call_id, name=name, content=content, is_error=is_error):
            if is_error:
                content = json.dumps({"is_error": True, "error": content})
            return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}
        case _:
            raise TypeError(f"Unknwn message type: {type(msg).__name__}")


def _to_groq_tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def _to_groq_tool_call(call: ToolCall) -> dict[str, Any]:
    return {
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": json.dumps(call.arguments),
        },
    }


def _parse_response(response: httpx.Response) -> ModelResponse:
    try:
        body = response.json()
        choice = body["choices"][0]
        message = choice["message"]
        usage = body["usage"]
        return ModelResponse(
            message=AssistantMessage(
                content=message.get("content") or "",
                tool_calls=tuple(_parse_tool_call(raw) for raw in message.get("tool_calls") or ()),
            ),
            usage=Usage(usage["prompt_tokens"], usage["completion_tokens"]),
            stop_reason=_STOP_REASONS.get(choice["finish_reason"], "other"),
        )

    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise ModelError(f"Invalid Groq response: {exc!r}") from exc


def _parse_tool_call(raw: dict[str, Any]) -> ToolCall:
    arguments = json.loads(raw["function"]["arguments"] or "{}")
    if not isinstance(arguments, dict):
        raise ValueError(f"tool arguments must be a JSON object, got {type(arguments).__name__}")
    return ToolCall(id=raw["id"], name=raw["function"]["name"], arguments=arguments)


def _error_detail(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (KeyError, ValueError, TypeError):
        return response.text[:200]


def _error_code(response: httpx.Response) -> str | None:
    """Groq's machine-readable error code, if the body has one (it isn't documented)."""
    try:
        code = response.json()["error"]["code"]
    except (KeyError, ValueError, TypeError):
        return None
    return code if isinstance(code, str) else None


def _retry_after(response: httpx.Response) -> float | None:
    """The Retry-After header in seconds; None if absent or not seconds (e.g. a date)."""
    try:
        seconds = float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None
    return seconds if seconds >= 0 else None
