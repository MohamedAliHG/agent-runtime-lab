"""GroqProvider contract.

Offline tests use httpx.MockTransport: a fake network that hands each request to
a Python function instead of sending it. They verify our *translation* between
our types and Groq's JSON — not that Groq behaves as we believe. The live test at
the bottom checks that belief, and only runs when GROQ_API_KEY is set.
"""

import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from agentruntimelab.messages import AssistantMessage, Message, Usage, UserMessage
from agentruntimelab.model import ModelError, ModelProvider
from agentruntimelab.providers.groq import GroqProvider

Handler = Callable[[httpx.Request], httpx.Response]


def groq_body(
    content: str | None = "Hello!",
    finish_reason: str = "stop",
    prompt_tokens: int = 12,
    completion_tokens: int = 3,
) -> dict[str, Any]:
    """A response body shaped like Groq's documented chat completion."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "queue_time": 0.01,
        },
    }


def make_provider(handler: Handler, **kwargs: Any) -> GroqProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqProvider(api_key="test-key", model="test-model", client=client, **kwargs)


def respond_with(body: dict[str, Any], status: int = 200) -> Handler:
    return lambda request: httpx.Response(status, json=body)


USER_HI = [UserMessage("hi")]


def test_is_a_model_provider() -> None:
    assert isinstance(make_provider(respond_with(groq_body())), ModelProvider)


# --- request translation: our types -> Groq JSON ---------------------------------


def test_request_targets_chat_endpoint_with_bearer_auth() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=groq_body())

    make_provider(handler).complete(None, USER_HI)

    request = seen[0]
    assert request.method == "POST"
    # A literal, not GROQ_CHAT_URL: comparing the constant to itself would prove nothing.
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"


def test_request_body_prepends_system_prompt_and_preserves_order() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=groq_body())

    history: list[Message] = [
        UserMessage("Hi, I'm Ali"),
        AssistantMessage("Hello Ali"),
        UserMessage("Name?"),
    ]
    make_provider(handler, max_tokens=256).complete("Be terse.", history)

    body = seen[0]
    assert body["model"] == "test-model"
    assert body["max_completion_tokens"] == 256
    assert body["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Hi, I'm Ali"},
        {"role": "assistant", "content": "Hello Ali"},
        {"role": "user", "content": "Name?"},
    ]


def test_request_body_has_no_system_message_when_system_is_none() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=groq_body())

    make_provider(handler).complete(None, USER_HI)

    assert seen[0]["messages"] == [{"role": "user", "content": "hi"}]


# --- response translation: Groq JSON -> our types --------------------------------


def test_response_is_translated_to_our_types() -> None:
    provider = make_provider(respond_with(groq_body("Ali.", "stop", 38, 3)))

    response = provider.complete(None, USER_HI)

    assert response.message == AssistantMessage("Ali.")
    assert response.usage == Usage(input_tokens=38, output_tokens=3)
    assert response.stop_reason == "end_turn"


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [("stop", "end_turn"), ("length", "max_tokens"), ("content_filter", "other")],
)
def test_finish_reason_is_normalised(finish_reason: str, expected: str) -> None:
    provider = make_provider(respond_with(groq_body(finish_reason=finish_reason)))

    assert provider.complete(None, USER_HI).stop_reason == expected


def test_null_content_becomes_empty_string() -> None:
    """Undocumented by Groq; e.g. a reasoning model can run out of tokens before answering."""
    provider = make_provider(respond_with(groq_body(content=None, finish_reason="length")))

    response = provider.complete(None, USER_HI)

    assert response.message == AssistantMessage("")
    assert response.stop_reason == "max_tokens"


# --- failures always surface as ModelError ---------------------------------------


@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
def test_http_error_becomes_model_error_with_status(status: int) -> None:
    body = {"error": {"message": "something specific", "type": "invalid_request_error"}}
    provider = make_provider(respond_with(body, status=status))

    with pytest.raises(ModelError) as excinfo:
        provider.complete(None, USER_HI)

    assert excinfo.value.status_code == status
    assert "something specific" in str(excinfo.value)


def test_non_json_error_body_still_becomes_model_error() -> None:
    """A proxy in front of Groq may answer with HTML, not Groq's JSON."""
    provider = make_provider(lambda request: httpx.Response(502, text="<html>Bad Gateway</html>"))

    with pytest.raises(ModelError) as excinfo:
        provider.complete(None, USER_HI)

    assert excinfo.value.status_code == 502


@pytest.mark.parametrize(
    "body",
    [{}, {"choices": []}, {"choices": [{"message": {}}]}, {"choices": "nope", "usage": {}}],
)
def test_malformed_success_body_becomes_model_error(body: dict[str, Any]) -> None:
    provider = make_provider(respond_with(body))

    with pytest.raises(ModelError):
        provider.complete(None, USER_HI)


def test_invalid_json_success_body_becomes_model_error() -> None:
    provider = make_provider(lambda request: httpx.Response(200, text="not json"))

    with pytest.raises(ModelError):
        provider.complete(None, USER_HI)


@pytest.mark.parametrize("exc_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_network_failure_becomes_model_error_without_status(
    exc_type: type[httpx.RequestError],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("simulated", request=request)

    with pytest.raises(ModelError) as excinfo:
        make_provider(handler).complete(None, USER_HI)

    assert excinfo.value.status_code is None


# --- failures say whether retrying can help --------------------------------------


def raised_by(handler: Handler) -> ModelError:
    with pytest.raises(ModelError) as excinfo:
        make_provider(handler).complete(None, USER_HI)
    return excinfo.value


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (429, True),  # rate limited: the limit resets
        (500, True),  # server errors: a hiccup or overload
        (502, True),
        (503, True),
        (504, True),
        (400, False),  # the same request fails the same way forever
        (401, False),
        (404, False),
        (413, False),
    ],
)
def test_http_errors_say_whether_retrying_can_help(status: int, retryable: bool) -> None:
    error = raised_by(respond_with({"error": {"message": "x"}}, status=status))

    assert error.retryable is retryable


@pytest.mark.parametrize(("header", "seconds"), [("2", 2.0), ("0.5", 0.5), ("0", 0.0)])
def test_retry_after_is_passed_on_in_seconds(header: str, seconds: float) -> None:
    error = raised_by(lambda request: httpx.Response(429, json={}, headers={"retry-after": header}))

    assert error.retryable
    assert error.retry_after == seconds


@pytest.mark.parametrize("header", ["Wed, 21 Oct 2026 07:28:00 GMT", "soon", "-1", ""])
def test_a_retry_after_that_is_not_a_number_of_seconds_is_ignored(header: str) -> None:
    """HTTP also allows a date here; we only use seconds, and fall back to backoff."""
    error = raised_by(lambda request: httpx.Response(429, json={}, headers={"retry-after": header}))

    assert error.retryable
    assert error.retry_after is None


def test_without_a_retry_after_header_there_is_no_retry_after() -> None:
    assert raised_by(respond_with({}, status=503)).retry_after is None


@pytest.mark.parametrize(
    ("exc_type", "retryable"),
    [
        (httpx.ConnectError, True),  # the network blinked
        (httpx.ReadTimeout, True),
        (httpx.ConnectTimeout, True),
        (httpx.UnsupportedProtocol, False),  # a bad URL stays bad
    ],
)
def test_network_failures_say_whether_retrying_can_help(
    exc_type: type[httpx.RequestError], retryable: bool
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("simulated", request=request)

    assert raised_by(handler).retryable is retryable


def groq_error(message: str, code: object = None) -> dict[str, Any]:
    error: dict[str, Any] = {"message": message, "type": "invalid_request_error"}
    if code is not None:
        error["code"] = code
    return {"error": error}


@pytest.mark.parametrize(
    ("code", "message"),
    [  # all seen in our M7/M8 runs
        (
            "tool_use_failed",
            "Tool call validation failed: attempted to call tool 'x' which was not in "
            "request.tools",
        ),
        ("tool_use_failed", "Failed to parse tool call arguments as JSON"),
        (
            "output_parse_failed",
            "Parsing failed. The model generated output that could not be parsed.",
        ),
    ],
)
def test_output_the_model_generated_badly_is_retryable(code: str, message: str) -> None:
    """The model sampled broken output; the same request, sampled again, may work."""
    error = raised_by(respond_with(groq_error(message, code=code), status=400))

    assert error.retryable
    assert error.status_code == 400


def test_the_error_code_is_shown_in_the_message() -> None:
    """So a log says which code Groq really sends, documented or not."""
    error = raised_by(respond_with(groq_error("bad call", code="tool_use_failed"), status=400))

    assert "(tool_use_failed)" in str(error)
    assert "bad call" in str(error)


@pytest.mark.parametrize("code", ["invalid_api_key", "model_not_found", 42, ["x"]])
def test_a_400_with_any_other_code_stays_not_retryable(code: object) -> None:
    error = raised_by(respond_with(groq_error("nope", code=code), status=400))

    assert not error.retryable


def test_a_malformed_success_body_is_not_retryable() -> None:
    """Groq answered 200 with something we can't parse: a bug, not a hiccup."""
    assert not raised_by(lambda request: httpx.Response(200, text="not json")).retryable


# --- live (opt-in) ---------------------------------------------------------------


@pytest.mark.skipif("GROQ_API_KEY" not in os.environ, reason="GROQ_API_KEY not set")
def test_live_groq_call() -> None:
    provider = GroqProvider(
        api_key=os.environ["GROQ_API_KEY"],
        model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
        # Reasoning models spend hidden tokens before answering, and those count
        # against this budget. At 64, gpt-oss-20b returned content="" with "max_tokens".
        max_tokens=1024,
    )

    response = provider.complete("Reply with one word.", [UserMessage("Say hello.")])

    assert isinstance(response.message, AssistantMessage)
    assert response.message.tool_calls == ()
    assert response.message.content.strip() != ""
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0
    assert response.stop_reason == "end_turn"
