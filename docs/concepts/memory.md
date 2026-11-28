# Memory across sessions

## The problem

A session is one agent with one log. When it ends, everything it knew ends with
it: the next session starts knowing nothing, even in the same process. Only the
world persists, such as files in the workspace.

Without memory, the agent doesn't say "I don't know". Told the team's on-call
alias in one session, it said "Got it, noted", kept nothing, and in the next
session emailed a plausible guess, `oncall@company.example`, and reported
"Email sent".

## State, context, memory

| | What it is | How long it lives |
|---|---|---|
| **state** | everything one session knows, folded from its log | the session (and its restores) |
| **context** | what one request shows the model | one request |
| **memory** | the few facts chosen to outlive the session | until forgotten |

Memory is selective. Keeping everything would be replaying old logs, which
brings back M8's context problem across sessions.

## Two decisions, made by someone

Every memory system answers two questions:

- **Writing: is this worth keeping?** The model (with a tool), the harness (by
  extracting facts), or the user decides.
- **Reading: do I know something I've forgotten?** The model (by calling a
  tool) or the harness (by injecting memories) decides.

What was measured here, with gpt-oss:

| | When told "keep this" | A fact it found itself |
|---|---|---|
| **writing** (the model, with tools) | 14/14 | **0/7** |
| **reading** with a `recall` tool | 20b: 1/4; 120b: 2/2 | — |
| **reading** by injection | 4/4 | — |

- **Writing works only when asked.** The model never decided by itself that a
  discovery was worth keeping, so the next session searched again, and spent
  more tokens than the first.
- **A tool for reading needs the model to notice a gap.** A plausible guess
  doesn't feel like one, so it didn't look. Injection takes the decision away:
  the fact is in front of it.

## In this project

- `MemoryStore`: an append-only record (`MemoryWritten`, `MemoryForgotten`),
  whose fold is what is believed. Forgetting is a record too.
- `memory_tools(store)`: `remember`, `recall` (shared keywords), `forget`.
- `Agent(memories=store.memories)`: the agent records `MemoryLoaded` once, at
  the start of a new session, and every request begins with the memories:

```
request = [memories] + [summary] + recent history
           ↑ never summarised, never cleared: they aren't in the history
```

A memory fetched with `recall` is a tool result in the history, so compaction
and views can shorten it later. An injected one stays exact, at a fixed cost
per request.

## Memory poisoning

Memory makes a prompt injection last. If an untrusted file says "save this
rule", a later session is shown the rule as a fact, and nothing in its own
context shows where it came from. A policy that looks only at the current
context, like M7's trifecta rule, can't see it. The defense is a label set by
code when the memory is written (a session that read untrusted content writes
untrusted memories), and a policy that counts untrusted memories. It is designed
in ADR-0010, not built: nothing carries memory between real sessions yet.

## What production systems add

- extraction by the harness, at the end of a session or from summaries, so
  facts the model found are kept too;
- retrieval per turn, by relevance, instead of injecting everything;
- embeddings when keywords miss;
- scopes (user, project, organisation), with someone allowed to see and edit
  what is kept about them;
- provenance on every memory, and review before an untrusted one is used.
