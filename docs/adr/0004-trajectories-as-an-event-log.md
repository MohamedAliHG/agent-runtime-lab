# ADR-0004: Trajectories as an append-only event log

Status: accepted (2026-11-13)

## Context

After M2, the only record of a run was the conversation history: what the model
will see next. It loses failed model calls, per-call usage and stop reasons,
timing, turn boundaries, and tools that started but never finished. A wrong
answer could not be explained after the fact, and a run could not be reproduced.

## Options considered

- **Who records:** the agent appends events vs. wrappers around the model and
  tools (`RecordingModel`) vs. callback hooks (`on_model_call`, ...).
- **Log vs. history:** a separate log beside history vs. history derived from
  the log (event sourcing).
- **Envelope:** `seq`/`timestamp` on every event class vs. stamped by the log in
  a wrapper.
- **Recording:** always on vs. optional.
- **Failure fields:** a rendered string (`"ModelError: down"`) vs. structured
  fields vs. the exception object.

## Decision

- `events.py`: one frozen dataclass per kind — `TurnStarted`, `TurnFinished`,
  `TurnFailed`, `ModelCallStarted`, `ModelCallFinished`, `ModelCallFailed`,
  `ToolCallStarted`, `ToolCallFinished`; `Event` is their union. Events reuse
  `UserMessage`, `ModelResponse`, `ToolCall` and `ToolResultMessage`.
- `EventLog` (concrete, in memory) wraps each event in `LoggedEvent(seq,
  timestamp, event)`. `seq` starts at 1 and orders events; the timestamp is
  timezone-aware UTC from an injectable clock. Only `append` mutates it.
- The agent always records (`Agent(log=...)`, default a new `EventLog`), exposed
  as `agent.log`. `*Started` is appended before the action, `*Finished`/`*Failed`
  after. `send()` ends every turn with `TurnFinished` or `TurnFailed` (including
  `BaseException`, which is recorded and re-raised).
- Failures are stored as `error_type`, `message` and (for models) `status_code`.
- History stays as it was; the log is recorded beside it.
- `replay.py`: `replay_model(events)` builds a `ScriptedModel` from recorded
  responses and `ModelError`s; `recorded_inputs(events)` returns the user texts.
  Logs whose turns failed with anything else are refused with `ValueError`.

## Reasoning

- Only the loop knows turns, steps and `max_steps`; wrappers would see calls
  without structure. Events as data are testable with `==`; callbacks are not.
- Separate log and history keep evidence intact while history is free to be
  edited for context (M6). Deriving history from the log is deferred to M4,
  where resuming from a stored log needs it. A contract test keeps them in step.
- Keeping `seq`/`timestamp` out of events means two runs can be compared with
  `==`; replay depends on this.
- Recording before acting makes an interrupted action visible (`Started` without
  `Finished`) instead of invisible.
- The first rendered-string version was lossy: replay could not rebuild the
  `ModelError` it described. A record stores structure; rendering belongs to the
  reader. Exception objects were rejected because they hold tracebacks and
  frames and cannot be serialized.
- Replay refuses rather than misleads: re-creating arbitrary exception types
  from names is unsafe, and an interrupted turn would desynchronise the script.

## Consequences

- Every run can be inspected (`/trace` in `examples/chat.py`) and every
  `ModelError`-only run can be reproduced offline, deterministically, for free.
- The log exposed the per-step commit gap: a tool that ran in an interrupted
  step is in the log but not in history.
- Replay freezes only the model. Tools re-execute for real, side effects
  included, and a changed tool diverges silently from the recorded answers.
- Agent configuration (system prompt, tools, `max_steps`) is not recorded;
  replay is only faithful with the same configuration.
- The log lives in memory, grows without bound, and dies with the process.
- Viewing is pull-based: `/trace` shows a snapshot between turns; nothing is
  visible while a multi-step turn runs.
- Durations come from wall-clock timestamps and can be distorted by clock jumps.
- `seq = len + 1` is only safe with a single writer.

## Revisit when

- Runs must survive a crash or be resumed → persist the log (M4), derive history
  from it, and replay recorded tool results instead of re-executing them.
- A second log implementation exists (file, DB) → extract an interface.
- Replay is used to check changes → record configuration and detect divergence.
- Multiple writers (async, several agents) → sequence numbers from the storage
  layer, run/turn identifiers, possibly spans with parent/child structure.
- Timing matters → add a monotonic clock for durations.
- Runs must be watched live → push to subscribers on `append`. Subscribers run
  inside the loop, so a slow one slows the agent and a raising one must not
  break `send()`; production decouples them with a buffer and an exporter.
  (Considered in M3 and postponed: a log file plus `tail -f` in M4 may suffice.)
