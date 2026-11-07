# ADR-0002: Model provider boundary and first adapter

Status: accepted (2026-11-07)

## Context

The agent must call an LLM, but the core must not depend on any provider.
Providers differ in wire format: where the system prompt goes, field names for
token usage, vocabulary for why generation stopped, error shapes. We also need
the harness to be testable without network, keys, cost or non-determinism.

## Options considered

- **Interface:** `typing.Protocol` (structural, checked only by a type checker)
  vs. `abc.ABC` (nominal, enforced at instantiation).
- **First provider:** Groq (fast, cheap, OpenAI-compatible) vs. Anthropic,
  OpenAI, or a local model via Ollama.
- **Client:** official SDK (`groq`, or `openai` pointed at Groq's base URL)
  vs. raw HTTP with `httpx` vs. stdlib `urllib` vs. `requests`.

## Decision

- Provider-neutral types (`Message`, `Usage`, `ModelResponse`, normalised
  `StopReason`) and a `ModelProvider` **ABC** with one method:
  `complete(system, messages) -> ModelResponse`.
- The system prompt is a separate argument, never a history message.
- Every failure leaves an adapter as `ModelError` (with `status_code` when HTTP
  produced one). No retries yet.
- `ScriptedModel`: a deterministic provider that replays a script and records
  every request.
- `GroqProvider` speaks **raw HTTP via `httpx`**; the `httpx.Client` is injectable.

## Reasoning

- ABC: we have no type checker, and an ABC fails loudly at runtime when a
  provider forgets `complete()`. Cost: adapters must inherit from our base class.
- Raw HTTP exposes the actual wire format — the main thing to learn here — in
  about 80 lines. SDKs mostly add retries and typed models, both of which we
  want to understand before delegating.
- `httpx` over `urllib`/`requests`: explicit timeouts, connection pooling, the
  same API for async (needed later), and `MockTransport` for offline tests of
  the translation logic.
- Translating at the edge keeps Groq's vocabulary (`finish_reason`,
  `prompt_tokens`, `max_completion_tokens`) inside one module.

## Consequences

- `Agent` and tests never see JSON, HTTP, or provider names.
- Offline adapter tests verify *translation*, not Groq's behaviour; they encode
  our beliefs about Groq. Only the opt-in live test checks those beliefs.
- Findings from the first live run:
  - Docs listed `llama-3.3-70b-versatile`, but it returned 404 for our account.
  - `openai/gpt-oss-20b` is a reasoning model: hidden reasoning tokens count
    against `max_completion_tokens`. With 64 tokens it returned empty content
    and `finish_reason: "length"`. Our mapping handled it; `Agent` does not
    yet react to `stop_reason`.
  - Input usage includes chat-template overhead (82 tokens for an 8-word prompt).
- Not handled yet: retries/backoff, closing the HTTP client, request IDs
  (`x_groq.id`) for tracing, provider-specific options (e.g. reasoning effort).

## Revisit when

- We add a second real provider (does the interface still fit?).
- Tool calling (M2) extends messages beyond plain text.
- We go async, or need retries, streaming, or per-provider options.
