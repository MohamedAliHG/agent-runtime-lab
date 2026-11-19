# ADR-0006: MCP as a tool source: a small synchronous stdio client

Status: accepted (2026-11-19)

## Context

After M4, every tool was a Python function we wrote and imported. Useful tools
already exist as MCP servers (time, files, git, browsers, ...), written in any
language and run as separate processes. Using them means talking to another
process: starting it, speaking its protocol, and surviving it being slow, wrong,
or dead. The tools also come with descriptions and hints that we did not write
and cannot check.

MCP is **tool access**, not agent-to-agent transport (see CLAUDE.md): an MCP
server is a source of `Tool`s, like `examples/tools.py`.

## Options considered

- **Client:** the official `mcp` SDK vs. our own client. The SDK covers every
  transport and feature, but it is async (anyio), it hides the protocol we want
  to learn, and it adds dependencies. Our own client is about 230 lines.
- **Transport:** stdio (a local child process, one JSON message per line) vs.
  Streamable HTTP (remote servers: POST plus SSE, sessions, OAuth).
- **Reading with a deadline:** a blocking `readline()` (hangs forever on a
  silent server) vs. a reader thread vs. `select()` with a deadline and our own
  line buffer.
- **Where MCP lives:** an adapter that turns server tools into ordinary `Tool`s
  (the agent is unchanged) vs. an MCP-aware agent with a new kind of tool.
- **Failures:** one exception type vs. separating "the tool failed", "the
  server refused", and "no usable reply".
- **Hints** (`readOnlyHint`, `idempotentHint`): trust them vs. ignore them vs.
  ignore by default and trust on request.
- **Lifecycle:** a process per call vs. one process per session.

## Decision

- `mcp.py` holds `McpServer`, a synchronous JSON-RPC 2.0 client over stdio:
  - `start(command, timeout)` runs the process (stdin and stdout piped,
    stderr discarded) and completes the handshake. The handshake sends
    `initialize` with our version, accepts any version in
    `SUPPORTED_VERSIONS`, then sends `notifications/initialized`. On any
    failure it stops the process and raises `McpError`.
  - `request(method, params)` sends one request and reads lines until the
    response with its own id arrives. On the way it skips notifications,
    answers `ping` with `{}` and any other server request with -32601, and
    drops responses to requests it stopped waiting for. The whole request has
    one deadline (`select()` plus a buffer), so the client never hangs, even
    while the server keeps sending lines. POSIX only.
  - `close()` closes the server's stdin, waits `CLOSE_GRACE`, then kills it.
    `McpServer` is a context manager.
- `tools(trust_hints=False)` pages through `tools/list` (`nextCursor`). It
  returns `Tool`s whose functions call `call_tool`. `ToolSpec` comes from
  `name`, `description` and `inputSchema`.
- `call_tool` returns the text blocks of the result. Other content is
  replaced by `[<type> content omitted]`. Errors:

  | Exception | Meaning | Did it act? |
  |---|---|---|
  | `McpToolError` | the tool ran and reported `isError` | yes, and it failed |
  | `McpError` (with `code`) | the server answered with a JSON-RPC error | no |
  | `McpNoReplyError` (an `McpError`) | timeout, exit, or garbage after sending | **unknown** ("may or may not have taken effect") |

  The agent's `execute_tool_call` turns all three into error results for the
  model. The type name in the result keeps them distinguishable in the log.
- `Tool.idempotent` is `trust_hints and (readOnlyHint or idempotentHint)`.
  By default an interrupted MCP call is reported as an unknown outcome on
  resume, never re-run.
- `examples/chat.py --mcp COMMAND [--trust-mcp-hints]` starts one server for
  the session, inside an `ExitStack` with the log. When a demo tool has the
  same name as a server tool, the server's tool replaces it, and the CLI says
  so.

## Reasoning

- The protocol is the lesson. It has three message shapes, a handshake, id
  matching, and the same pattern LSP uses. An SDK would hide exactly that. The
  project is synchronous until concurrency is a real need (ADR-0001), so an
  async SDK would be pulled in for one feature.
- stdio covers local servers, the common case, and needs no networking,
  sessions or auth. HTTP adds those problems without teaching more about tools.
- The protocol logic (`request`, `_handshake`, `_answer`) is separate from the
  I/O (`_send`, `_read_line`). Going async (M10) changes only the I/O: a single
  reader routes responses to waiters by id.
- Producing ordinary `Tool`s means the agent, the event log, resume and replay
  work with MCP tools without any change. Tests prove it: a server crash in the
  middle of a turn is an error result, and the turn continues.
- The three-way error split follows what the caller can conclude. A refusal
  means nothing happened. An unanswered call may have acted, which is the same
  at-least-once/at-most-once question as M4's interrupted tools.
- Hints are claims by code we didn't write. The MCP spec says to treat them as
  untrusted unless the server is trusted. A wrong `idempotentHint` would let a
  side effect run twice after a crash, so trusting it is an explicit opt-in.
- One process per session: starting a server and doing the handshake can take
  seconds (`uvx` downloads on first run), and servers may keep state between
  calls.
- The deadline check runs on every loop iteration, not only when nothing
  arrives. Mutation testing found the first version never timed out against a
  server that floods notifications.

## Consequences

- Any stdio MCP server's tools can be used by the agent, from any language.
- `SessionStarted` records tool names. A session saved with `--mcp` can't be
  continued without it, or after the server adds, renames or removes a tool.
  That is M4's configuration check doing its job. It also means a server update
  can make old sessions unresumable.
- A crashed server is not restarted. Every later call fails at once with
  `McpError("the server is not running")` until the program restarts. Server
  state (open files, logins) is lost with it.
- On a timeout we stop waiting but don't send `notifications/cancelled`. The
  server may keep working, and its late response is dropped.
- One slow tool blocks the whole agent: a request is synchronous and has a
  single timeout for all tools.
- Tool descriptions and schemas go to the model unfiltered. A server can
  inject instructions into the prompt ("tool poisoning"), and arguments are
  not checked against `inputSchema`.
- Only text results reach the model. Images, resources, `structuredContent`,
  prompts, and resources as a feature are ignored. `notifications/tools/list_changed`
  is ignored, so the tool list is fixed at start.
- The server's stderr is discarded, so its own error messages are lost.
- The command is the trust boundary. `uvx some-server` downloads and runs code
  with the user's permissions, environment variables (API keys) included.
- `close()` kills only the direct child. A launcher that doesn't forward the
  signal could leave the real server running. Closing stdin, the normal path,
  reaches the server itself.
- Several servers, or two servers with the same tool name, are not handled.

## Revisit when

- Remote servers are needed → Streamable HTTP (sessions, SSE, OAuth), likely
  through the SDK once the protocol is understood.
- Async arrives (M10) → one reader per connection routing responses by id;
  concurrent tool calls; cancellation with `notifications/cancelled`.
- Several servers in one agent → namespace tool names (Claude Code uses
  `mcp__<server>__<tool>`), one `McpServer` per server.
- Long sessions with flaky servers → restart and re-handshake on
  `McpNoReplyError`, with a crash-loop limit.
- Server output is needed for debugging → capture stderr to a file, without
  letting a full pipe block the server.
- Untrusted servers are used (M7) → run them in a sandbox or container, pin
  versions, show descriptions to the user on first use, validate arguments
  against `inputSchema` (the floating M2 item).
- Results with images or structured data matter → map content blocks to
  richer tool results than `str`.
