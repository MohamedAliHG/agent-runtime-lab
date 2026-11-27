# Context engineering

## The problem

A model is stateless: every call sends it everything it should know. An agent
adds to that every step, a tool call and its result. If every call resends the
whole record:

- **input grows with the square of the steps**, because call k resends calls 1
  to k−1;
- **one large tool result can break a session for good**: every later request
  carries it, and restoring the session restores the problem;
- **old content can mislead**: an old denial turned "no" into "never" (M7).

Here, eight log files of 100 lines each made the 4th request too large for
Groq's free tier (8,965 tokens against 8,000), and the run died.

## The record is not the context

- **The record** is what happened: the event log and the history folded from
  it. It only grows. Traces, replay, evals and permission checks need all of it.
- **The context** is what one request shows the model. It can leave things
  out, *because* the record keeps them.

In this project, the agent builds every request as `view(compacted(state))`:

```
history (whole) ──compacted──► summary + recent history ──view──► request
```

## The techniques

From cheap and deterministic to expensive and random:

| Technique | What it does | Recorded? |
|---|---|---|
| cap results | a long result keeps its start and end | no: a pure function |
| clear old results | old results become a short note | no: a pure function |
| better tools | the tool returns less: lines, not files | nothing to record |
| compaction | a model summarises the older history | **yes**: a model's answer can't be recomputed |
| offload and retrieve | content goes elsewhere, the model gets a handle | (M9) |

**The rule for recording:** a pure function of the record can be recomputed, so
it isn't stored. A model's summary, like a person's approval, can't be
recomputed, so it is an event (`ContextCompacted`).

**Invariants every technique keeps:**
- whole steps only: a tool result never loses the call that asked for it;
- the results the model just asked for stay in full;
- the instruction being carried out is shown word for word.

## What clearing loses

Clearing drops the *evidence*. What the model *concluded* from it ("day-01:
no error") survives only if it was written into the context. gpt-oss writes no
text next to its tool calls, and its reasoning isn't sent back. So after
clearing, it read the same file again, and again. Asking it to write notes
didn't help.

**Clearing is safe only if the conclusions survive somewhere else:** in the
model's own text, in a note tool, or in a summary.

## Tool design is context design

The same question, "which file holds error E-4471?", with a `search_files`
tool: 585 tokens and 2 calls, on files 4× larger than the ones that had killed
the run. The tool returned the one line that mattered, so there was nothing to
manage.

That is search's best case, a needle with an exact string. "Each day's highest
latency" needs every line of every file, and no search returns it. **Fit the
tool to the question, and manage the context for what is left.**

## Compaction

When the last request measured more than a threshold, the agent asks the model
to summarise everything before the newest steps. Later requests show the
summary in place of what it covers. The history stays whole.

- **A rolling summary:** each new summary is written from the earlier summary
  plus what came after, and replaces it. The size stays bounded, but a fact
  from the start passes through every summary, and each pass could drop it
  (the "telephone game"). Measured here: no fact lost through up to three
  re-summaries, in 3 runs.
- **It reacts one step late:** the trigger is the size of the *last* request,
  so the next one can grow by a whole step first. The largest request is about
  the threshold plus the largest step, so leave that margin under the limit.
- **It isn't free:** it adds model calls and output tokens. It pays off when
  the summary is much smaller than what it replaces: here, one summary of about
  1,400 characters stood in for six files of 5,400.
- **It can fail:** an empty summary is a failure, retried like any model call.
  If it can't be written, the turn fails rather than sending a request that is
  probably too large.

## Measure the control first

With gpt-oss-20b, the latency task failed *without* compaction: the model
stopped after six of eight files, or misread a maximum. A failure with
compaction would then prove nothing about the summary. gpt-oss-120b passed the
control, so the comparison could be made with it.

## What production systems add

- a tokenizer, to count a request before sending it;
- summaries written by a cheaper model;
- prompt caching, which rewards a stable start of the request: compact rarely,
  in large chunks, rather than clearing something every step;
- context limits in the hundreds of thousands of tokens, which make compaction
  rarer but not unnecessary: long contexts cost more, and models use them less
  well.
