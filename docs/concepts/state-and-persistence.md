# State and persistence: events, fold, resume

## State is a fold over events

```
state = apply(apply(apply(AgentState(), e1), e2), e3) ...  ==  fold(events)
```

The log is the truth; the state is what the agent knows, derived from it. One
pure function, `apply(state, event) -> state`, is used both live (as each
event is recorded) and on restore (over the whole file). With one function, the
two paths can't disagree.

`apply` is also a state machine: it refuses events that can't happen in the
current state, such as a turn inside a turn or a result for a call that isn't
running. A file whose lines all decode can still make no sense as a sequence,
and the state machine catches that.

## Validate, persist, publish

```python
def _record(self, event):
    state = apply(self._state, event)   # 1. refuse impossible events
    self._log.append(event)             # 2. on disk (fsync) before anything changes
    self._state = state                 # 3. only now does the agent change
```

If step 1 or 2 fails, the agent is exactly as it was. This is one instance of a
general rule: never change durable state on the way to a refusal.

## A new process has no local variables

To continue a turn after a crash, everything the loop needs must be in the
state:
- the turn's message;
- where it starts in history;
- its usage;
- how many model calls finished;
- the answer, once given;
- the calls left;
- the call running.

The loop then reads its next action from the state alone. `send()` and
`resume()` differ only in the event that enters the loop (`TurnStarted` or
`TurnResumed`).

Temporal solves the same problem the other way round. It keeps the local
variables and rebuilds them by re-running the workflow code against the
recorded results, which is why that code must be deterministic.

## Model calls and tool calls are not alike

| | started, never finished | continuing means |
|---|---|---|
| model call | produced nothing, changed nothing | call again, **same step** |
| tool call | may have changed the world | re-run **only if idempotent**, else report "unknown outcome" |

A tool is *idempotent* if running it twice has the same effect as running it
once. That is not the same as giving the same result: `get_current_time` returns
a different time each call, but changes nothing. Re-running an interrupted call
is *at-least-once* (risk: twice). Never re-running it is *at-most-once* (risk:
never). An idempotency key (Stripe-style) makes a side effect safe to repeat,
which turns at-least-once into effectively once.

## Events vs. snapshots, and file vs. database

These are two separate choices:

| | events (what we store) | snapshots / checkpoints |
|---|---|---|
| stores | every fact, append-only | the state at a point |
| restore | fold all events | load the latest snapshot |
| history of how we got here | complete | lost, unless kept |

A snapshot is a cache of the fold at some `seq`. It can be added when restore
gets slow, without changing what the truth is. JSON lines vs. SQLite is a
storage choice, independent of events vs. snapshots.

## How others do it

| | stores | continues by |
|---|---|---|
| **this project** | events (JSONL) | folding events into state; the loop reads its position from state |
| **LangGraph** | state checkpoints per step (SQLite/Postgres checkpointers) | reducers merge node outputs into state (like `apply`); the graph records which node runs next |
| **Temporal** | an event history per workflow | replaying deterministic code against recorded results; activities retried by policy |
| **Claude Code** | the session transcript as JSONL | reloading the transcript as conversation history |

## What production systems add

- snapshots plus compaction of old events;
- storage built for many sessions and many writers (databases, logs with
  server-assigned offsets);
- automatic resume by a supervisor, with crash-loop limits;
- retries with backoff and jitter for transient errors;
- idempotency keys for side effects;
- schema migrations for old logs;
- encryption and redaction of what is stored.
