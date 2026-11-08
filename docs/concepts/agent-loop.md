# The agent loop

## The idea

A model cannot execute anything. Tool calling is a protocol: the model *asks*
for a tool by emitting a structured request, the harness *does* it and returns
the result as a new message, and the model continues. Repeating this until the
model answers without asking is the agent loop (often called ReAct: reason, act,
observe).

```
send(text)
  ├─ model.complete(system, history, tool specs)
  │     ├─ tool calls?  → run each → commit [request + results] → loop
  │     └─ no tool calls → commit answer → return TurnResult
  └─ max_steps reached → return TurnResult(stop_reason="max_steps")
```

In this project: `Agent.send()` runs the loop; `execute_tool_call` runs one
call; `ToolSpec` is what the model sees, `Tool` is what the harness runs.

## What the loop must guarantee

- **Every tool call gets exactly one result**, paired by id, before the next
  model call. The protocol rejects anything else, so failures become results.
- **The model's own request is resent with the result.** The model is
  stateless: without its request in history, a result answers a question it
  never asked.
- **The loop ends even if the model never stops.** `max_steps` makes it finite
  by construction.
- **The record follows reality.** Once a tool has run, the step stays in history
  even if a later call fails.

## Where errors go

Route each error to whoever has the information and ability to recover:

| Error | Goes to |
|---|---|
| Tool failed, unknown tool, bad arguments | the model, as an `is_error` result |
| Model/provider failed | the caller, as `ModelError` |
| Ctrl-C, process exit | the process (never swallowed) |

## Costs and risks

- Tool specs are input tokens on every call; each loop step resends history.
- Tool arguments are untrusted model output. Type hints don't enforce types;
  values that reach paths, shells, queries or URLs are attack surface.
- `is_error=False` only means "did not raise", not "was correct".
- A timeout after a side effect is ambiguous; better error text can describe the
  uncertainty but not resolve it — that needs idempotency or a status check.

## What production systems add

Schema validation of arguments, per-tool timeouts and permissions, sandboxed
execution, parallel tool execution, loop detection, a final tools-disabled call
when the step limit is hit, human approval for irreversible actions, and
token/cost budgets per run.
