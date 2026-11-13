# Trajectories: history vs. the event log

## Two records, two readers

| | History | Event log (trajectory) |
|---|---|---|
| Answers | What will the model see next? | What happened? |
| Reader | the model | developers, debugging, replay, evals |
| May be edited | yes (truncate, summarise — M6) | never: append-only |
| Contains failures | no | yes |

If they were one object, every context optimisation would destroy evidence.

## Events

An event is an immutable fact in the past tense (`ToolCallFinished`, not
`status = "done"`). The log only grows. Order comes from a sequence number, not
from timestamps: clocks jump and events can share a millisecond.

In this project: `events.py` defines the eight event kinds; `EventLog` stamps
each with `seq` and a UTC timestamp; `Agent` records into `agent.log`.

```
send("2x3?")
  #1 TurnStarted        #4 ToolCallStarted   ← before the tool runs
  #2 ModelCallStarted   #5 ToolCallFinished
  #3 ModelCallFinished  ...  #8 TurnFinished | TurnFailed
```

## Record the attempt before the outcome

`*Started` is written before acting. If the process is interrupted, the log
shows `Started` with no `Finished`: the ambiguous case ("did the email go out?")
becomes visible instead of silently missing. Visible is not resolved — that
takes idempotency (M4).

## Store structure, render on read

A record has more than one reader. A string formatted for a terminal
(`"ModelError: down"`) was lossy for the next reader, replay, which needed type
and message separately. Store fields; let each reader render them.

## Replay

Replay feeds the recorded model responses back through `ScriptedModel` and
re-runs everything else. Because the model is frozen, replay answers questions
about the harness and tools ("does my fix change this run?"), never about the
model ("would it answer differently?" — that needs the real model: evals).

Limits here: tools really re-execute (side effects repeat), a changed tool
diverges silently from the recorded answers, configuration is not recorded, and
logs that ended in anything but a `ModelError` are refused.

## What production systems add

Persistent, append-only storage; run and span identifiers with parent/child
nesting (OpenTelemetry, with GenAI conventions for model and tool spans);
trace viewers (LangSmith, Langfuse); replay that returns recorded side-effect
results instead of re-executing them and detects non-determinism (Temporal);
redaction of secrets and personal data before anything is written.
