# Stateless model, stateful harness

## The idea

An LLM API call is a pure function: `(system, messages) -> next message`.
The server keeps nothing between calls. Everything we perceive as an agent's
continuity — conversation, identity, goals, memory — exists only because the
**harness** chooses what to put into the next request.

```
Agent._history  ──(argument)──►  ModelProvider.complete()  ──►  ModelResponse
   STATE                          stateless function            result
```

In this project: `Agent` owns the state; `ModelProvider` implementations must
not keep conversation state (`ModelProvider` docstring, ADR-0002).

## Consequences

- **The harness controls what the model knows.** Leave a message out of the
  request and, for the model, it never happened. This is the foundation of
  context engineering (M6) and memory (M7).
- **Cost grows quadratically.** Each call resends the whole history, so call
  *k* costs ~*k* turns of input and a conversation of *n* turns costs ~*n²/2*.
  Usage also includes hidden overhead: chat-template tokens and, for reasoning
  models, reasoning tokens.
- **Isolation is our responsibility.** Two agents sharing one provider are
  isolated only if our code gives each its own state. Shared mutable state
  (e.g. a mutable default argument) silently merges conversations.
- **Anything spanning calls is the harness's job:** totals, budgets, limits,
  retries, logs. The provider sees unrelated requests, not conversations.

## Testing it

Swap the real model for `ScriptedModel`, which replays a script and records
every request. Tests then assert on *what the model was sent* — exact and
deterministic — rather than on what a real model happened to reply.

## Failure semantics

`Agent.send()` is all-or-nothing: history changes only after a successful call.
But a timeout is ambiguous — the provider may have completed the call while we
never saw the response. For a chat turn that is harmless; for actions with side
effects it is the root of the duplicate-execution problem (idempotency, M4).

## What production systems add

Retries with backoff, request IDs for tracing, persisted conversations,
provider-side prompt caching (an optimisation of repeated prefixes — it never
changes outputs), context truncation/compaction, and per-run budgets.
