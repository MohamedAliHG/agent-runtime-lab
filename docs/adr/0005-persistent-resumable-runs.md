# ADR-0005: Persistent, resumable runs — the event log as the source of truth

Status: accepted (2026-11-16)

## Context

After M3 the event log lived in memory and died with the process. A crash lost
the conversation, and a turn cut off mid-way lost the user's message and left
no way to tell whether its last tool call had taken effect. History was a
second record beside the log, kept in step only by a test, and the agent's
configuration was not recorded, so a log could not say what produced it.

## Options considered

- **Storage:** a JSON-lines file vs. SQLite vs. a database/checkpointer service.
- **What is stored:** events only, with state derived (event sourcing) vs. state
  snapshots (checkpoints, as in LangGraph) vs. both.
- **Restore:** fold the events with the same function used live vs. separate
  restore code.
- **One writer:** `flock` vs. `lockf` vs. a lock/pid file vs. no lock.
- **A different configuration on restore:** refuse vs. accept vs. migrate.
- **An unfinished turn on restore:** close it as abandoned vs. offer to resume
  it vs. resume automatically.
- **A tool call that started but never finished:** always re-run
  (at-least-once) vs. never (at-most-once) vs. per-tool opt-in.
- **Continuing a turn:** a second loop for resume vs. one loop that reads its
  next action from the state vs. replaying the loop's code against recorded
  results (Temporal).
- **Model-call retries:** now vs. with budgets in M5.

## Decision

- **File format** (`codec.py`): one `LoggedEvent` per line as JSON, with `"v": 1`
  on every line. Unknown kinds, missing or extra fields, and other versions raise
  `ValueError`. Adding an event kind or a field with a default is backward
  compatible and needs no version bump.
- **Persistence** (`EventLog.open(path)`): `append` writes, flushes and fsyncs
  before returning. On load, a torn last line (no newline) is cut off. An invalid
  committed line, or a gap in `seq`, refuses the whole file without changing it.
  An exclusive non-blocking `flock` makes a second writer fail with
  `LogLockedError`. The lock is taken before loading and released on close or
  when the process dies.
- **Configuration** (`SessionStarted`): the first event records the system
  prompt, tool names and `max_steps`. An agent restored with a different
  configuration is refused before anything is written.
- **State** (`state.py`): `AgentState` holds history, pending messages, usage and
  the open turn. The open turn's fields are its message, its start in history,
  its usage, the number of model calls finished, the answer, the calls still to
  run, and the call running. `apply(state, event)` is pure and refuses events
  that can't happen in that state. `fold(events)` rebuilds state on restore.
  Live, `Agent._record` validates (`apply`), persists (`log.append`), then
  publishes the new state.
- **Resume:**
  - Restoring leaves an unfinished turn open and writes nothing.
  - `agent.unfinished_turn` shows the cut-off message.
  - `agent.resume()` records `TurnResumed` and continues the turn.
  - `send()` on an unfinished turn records `TurnFailed("Abandoned")` first.
  - `send()` and `resume()` enter the same loop. Each iteration does what the
    state says comes next:
    1. finish the interrupted call;
    2. run the next call;
    3. return the answer;
    4. stop at `max_steps`;
    5. otherwise call the model at `step + 1`.
- **Interrupted tool calls:** `Tool(..., idempotent=False)`. An interrupted call
  is re-run only if its tool is idempotent. Otherwise it gets an error result
  saying its outcome is unknown, and the model decides what to do.
- **Model calls:** a call that started but never finished produced nothing, so
  the state is as if it never started, and continuing repeats the same step.
  `step` counts finished calls.
- **The chat CLI:** `chat.py --session FILE` saves and restores, and asks whether
  to resume a cut-off turn (default no).
- **Retries are postponed to M5** (see Revisit when).

## Reasoning

- **Events, not snapshots.**
  - The log already existed and already was the evidence.
  - Storing state as well would create a second truth that can disagree with it.
  - A snapshot is a cache of `fold` up to some `seq`: it can be added later
    without changing the model.
- **JSON lines, not SQLite.**
  - Appending one line matches an append-only log.
  - Files are readable with `cat` and `tail -f`, and need no dependency.
  - The format question (JSONL or SQLite) is separate from the events-or-state
    question; we could switch storage without changing the model.
- **One `apply` for live runs and for restore.** Two code paths drift, and the
  bug only shows on the restore path, which is the rarely used one.
- **Validate, persist, publish.** This order means that a refused or unwritten
  event never changes the agent. Elsewhere the rule is the same: never change
  durable state on the way to a refusal.
- **`flock`, not `lockf`.**
  - `flock` locks the open file description, so a second open in the same
    process is refused too, and the kernel releases the lock if the process is
    killed.
  - `lockf` locks per process.
  - A pid file can be left behind by a dead process.
  - The lock covers read-then-decide-then-write, not just single appends:
    without it, two writers would decide from stale state (check-then-act).
- **Refuse a different configuration.** History was produced under the logged
  prompt and tools. Continuing under others would leave a log that no single
  configuration explains.
- **Resume, offered rather than automatic.** Resuming can make paid model calls
  and can surface an "unknown outcome" to the model. A person should choose.
- **Opt-in idempotency.** A wrong `True` sends the email twice; a wrong `False`
  costs one "unknown outcome" message. Idempotency belongs to how a tool is
  implemented (an idempotency key makes a charge safe to repeat), so the tool's
  author declares it. It is harness policy, so it lives on `Tool` and not on
  `ToolSpec`, which is what the model sees.
- **One state-driven loop.** Anything the loop needs in order to continue must
  be state, not local variables, because a new process has no locals. Then
  resume needs no code of its own. Temporal keeps the locals and rebuilds them
  by re-running deterministic code; we chose explicit state instead.
- **Retries later.** M4's problem was "a crash loses the run". A failed model
  call loses nothing (the turn is recorded as failed). Retries need a
  demonstrated problem (rate limits during eval runs, M5) and interact with
  budgets.

## Consequences

- A session survives a crash. It continues with the same history, usage and
  configuration. A cut-off turn continues without redoing model calls that
  finished or tool calls that have a result.
- History is derived from the log; there is no second record to keep in step.
- Logs that decode line by line but make no sense as a sequence are refused.
- Limitations:
  - **Writers:**
    - A single writer only.
    - The lock covers files, not two agents sharing one in-memory `EventLog`.
    - `flock` is POSIX-only and advisory: readers and `tail -f` are unaffected.
    - It is unreliable on NFS.
  - **Durability:**
    - A write that fails mid-line in a live process (disk full) leaves garbage
      mid-file, which the next open refuses.
    - The directory is not fsynced after the file is created.
    - After a failed fsync it is unknown whether the line reached the disk.
  - **Configuration:** only tool *names* are compared, not their specs. The
    model name is not part of the configuration (a session may switch models).
  - **Restore:** it reads and folds the whole file, and `apply` copies history
    tuples. The cost grows with the session.
  - **Interrupted calls:**
    - The model is only *told* about an unknown outcome and may repeat the
      action anyway.
    - An idempotent re-run records no second `ToolCallStarted`, so the
      `Started`→`Finished` time includes the time the process was dead.
  - **Replay:** it does not reproduce an "unknown outcome" result. Replay
    re-runs tools for real.
  - **Abandoned turns:** the `Abandoned` timestamp is when a new message was
    sent, not when the process died.
  - **Tools run one at a time:** parallel tool calls would need a set of running
    calls in the state.

## Revisit when

- **Restore gets slow** (long sessions) → snapshot `(seq, AgentState)` beside the
  log, and fold only the events after it.
- **Many sessions need to be queried or listed** → SQLite (one row per event),
  keeping the same events and `fold`.
- **Several writers or processes** (async, several agents) → per-run logs or
  storage-assigned sequence numbers; locks beyond one file.
- **Something resumes automatically** (a supervisor restarting crashed agents) →
  count failures in the state, or a crash loop can retry forever.
- **Rate limits or 5xx errors interrupt real work** (expected with eval suites
  in M5) → a model-call retry policy:
  - the provider classifies errors (`ModelError.retryable`, `retry_after`);
  - every attempt is logged, and `ModelCallFailed.retryable` is recorded so
    replay makes the same decision;
  - exponential backoff with full jitter;
  - `Retry-After` is followed, giving up if it exceeds the cap;
  - retries don't count as steps.
- **Tools with real side effects** (email, payments) → pass the tool call's id
  as an idempotency key; consider asking a human on an unknown outcome.
- **Parallel tool calls** → `running` becomes a set.
- **Tool specs change between versions** → record specs (or their hash) in
  `SessionStarted`.
