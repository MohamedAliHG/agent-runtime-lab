# ADR-0003: Tool calling and the agent loop

Status: accepted (2026-11-08)

## Context

The model can only produce text; it cannot act. Tool calling lets it *request*
actions that the harness executes. This changes the harness from one model call
per user message to a loop, and forces decisions about message types, tool
definitions, termination, failure semantics, and error routing.

## Options considered

- **Message types:** optional fields on one `Message` (OpenAI style) vs. content
  blocks (Anthropic style) vs. one class per kind.
- **Tool definition:** decorator generating a schema from type hints vs. explicit
  dataclass with a hand-written JSON Schema vs. an ABC per tool.
- **`send()` result:** bare assistant message vs. a `TurnResult`.
- **Atomicity:** whole turn all-or-nothing vs. commit per step.
- **Tool errors:** every `Exception` becomes a result for the model vs. only a
  dedicated `ToolError`, other exceptions propagate.

## Decision

- `UserMessage`, `AssistantMessage(content, tool_calls)`, `ToolResultMessage
  (call_id, name, content, is_error)`; `Message` is their union.
- `ToolSpec` (name, description, JSON Schema) is what the model sees; `Tool`
  pairs it with a function called as `function(**arguments)`.
  `ModelProvider.complete` accepts only `ToolSpec`s.
- `Agent.send()` loops until the model answers without tool calls or
  `max_steps` (default 10) model calls are reached, and returns `TurnResult`
  (text, stop reason, per-turn usage, the turn's messages).
- History is committed per step: an assistant tool request together with all of
  its results. Before the first successful model call nothing is committed.
- `execute_tool_call` returns exactly one result per call. Unknown tools and any
  `Exception` become `is_error` results; `BaseException`s (Ctrl-C) propagate.

## Reasoning

- One class per kind makes invalid states (a user message with tool calls, a
  result without an id) unrepresentable, and simplifies the step-commit logic.
- Explicit schemas keep what the model sees visible in our code; generating them
  is a later convenience once we've written enough by hand.
- Separate `ToolSpec` means a provider structurally cannot execute a tool.
- `TurnResult` fixes M1's blind spot (callers could not see `stop_reason`) and
  makes the trajectory of a turn observable.
- Per-step commits keep history true to side effects: rolling back a turn after a
  tool ran would hide that it ran, inviting duplicate actions.
- Bad model arguments surface as `TypeError`, indistinguishable from bugs without
  schema validation, so all exceptions go to the model for now.
- `max_steps` makes the loop finite by construction; the harness does not trust
  the model to stop.

## Consequences

- M1's `Message(role, content)` was replaced; M1 tests changed only in their
  constructors, confirming the refactor preserved behaviour.
- Bugs inside tools reach the model instead of the developer; they are visible
  in `TurnResult.messages`.
- Tool arguments are not validated against their schema. Python type hints are
  not enforced, so wrong types can "succeed" (e.g. `"abc" * 3`).
- History may end without a final answer (after `max_steps` or a mid-loop
  failure); it is still valid because every call has its result.
- Groq specifics: arguments travel as a JSON string, `is_error` has no wire field
  and is encoded in the content, tool-call responses may omit `content`.
- Live finding: `openai/gpt-oss-20b` calls tools correctly through this loop.

## Revisit when

- Tools multiply or wrong-type arguments cause real failures → validate
  arguments against `ToolSpec.parameters` (and possibly introduce `ToolError`).
- Tools need timeouts, permissions, or sandboxing.
- Tools are slow and independent → parallel execution (likely with async).
- Runs hit `max_steps` often → a final tools-disabled call, or loop detection.
