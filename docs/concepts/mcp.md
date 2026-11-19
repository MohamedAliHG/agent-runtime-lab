# MCP: tools in another process

## What it is

An MCP server is a program that offers tools. The agent starts it as a child
process and talks to it over its stdin and stdout: one JSON message per line,
in JSON-RPC 2.0. The tools run **in the server's process**. Our side only sends
the name and arguments and reads back the result.

In this project, MCP is a **tool source**, like `examples/tools.py`. It is not
how agents talk to each other.

## Three message shapes

```
request       {"jsonrpc":"2.0", "id":7, "method":"tools/call", "params":{...}}
response      {"jsonrpc":"2.0", "id":7, "result":{...}}   or   "error":{"code":..., "message":...}
notification  {"jsonrpc":"2.0", "method":"notifications/progress", "params":{...}}   (no id: no reply)
```

You tell them apart by their fields. A message with `method` was sent *to* you:
it's a request if it also has an `id`, and a notification if it doesn't. A
message without `method` is a response, and its `id` says which request it
answers. Both sides may send requests; the server pings us, for example.

## A session

```
start process ─► initialize (our version) ─► result (its version, serverInfo)
              ─► notifications/initialized
              ─► tools/list (pages: nextCursor) ─► tools/call ... tools/call
close stdin   ─► server exits (or is killed after a grace period)
```

## Never hang: one deadline per request

A pipe read blocks until data comes. A silent server would freeze the agent
forever. The client waits with `select()` until a deadline and keeps its own
buffer of partial lines. The deadline is checked on every line, so a server that
talks endlessly without answering still times out.

## Three ways a tool call can fail

| What came back | Exception | Did the tool act? |
|---|---|---|
| a result with `isError: true` | `McpToolError` | yes, and it failed |
| a JSON-RPC `error` | `McpError` | no: the server refused |
| nothing usable (timeout, exit, garbage) | `McpNoReplyError` | **unknown** |

All three become error results the model can read. The third is M4's question
again: re-running the call is at-least-once, not re-running it is at-most-once.

## What we take on trust

| | written by | we... |
|---|---|---|
| the command (`uvx mcp-server-time`) | whoever published the package | run it with our permissions |
| `serverInfo.name` | the server | show it, never decide on it |
| descriptions and schemas | the server | send them to the model unfiltered |
| hints (`readOnlyHint`, `idempotentHint`) | the server | ignore them unless `trust_hints` |

A wrong description misleads the model, which can still say no. A wrong
`idempotentHint` misleads the *harness*, which re-runs a side effect after a
crash without asking anyone.

## How others do it

| | client | tool names |
|---|---|---|
| **this project** | own sync client, stdio only | as the server names them |
| **Claude Code** | stdio and HTTP servers from config | `mcp__<server>__<tool>` |
| **OpenAI Agents SDK, LangChain adapters** | the official async SDK | server tools converted into the framework's own tools, as we do |
| **LSP** (editors and language servers) | same JSON-RPC pattern over stdio | not tools: completion, diagnostics, ... |

## What production systems add

- Streamable HTTP for remote servers, with sessions and OAuth;
- async clients: many calls in flight, matched by id, cancellation;
- restart and re-handshake of crashed servers;
- tool-list refresh on `notifications/tools/list_changed`;
- namespacing when several servers are used;
- sandboxes, pinned versions, and user approval of new or changed tools.
