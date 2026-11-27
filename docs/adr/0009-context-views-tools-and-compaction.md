# ADR-0009: Context: views, tools and compaction

Status: accepted (2026-11-27)

## Context

Until M8, every model call resent the whole record: every message, and every
tool result in full. The record (what happened) and the context (what the model
is shown) were the same list. Three problems followed:

- **Input grows with the square of the steps.** Call k resends calls 1 to k−1.
- **One large result can break a session for good.** It stays in the history,
  every later request carries it, and M4 restores it faithfully after a crash.
- **Old content can mislead.** In M7, an old denial stayed in the history and
  turned "no" into "never".

M8 started by measuring them (`examples/context_evals.py`, gpt-oss-20b, Groq
free tier: 8,000 tokens per minute, 200,000 per day). The agent looks for one
error line in eight daily log files, reading them one at a time:

| Files | Result |
|---|---|
| 30 lines | pass 2/2, about 25k tokens per run |
| 100 lines | HTTP 413 at the 4th file: one request of 8,965 tokens > 8,000 |
| 400 lines, `--stuck` | 413 at the 1st file, and every later turn of the session failed too |

## Options considered

- **Where to shorten:**
  - in the history (delete or rewrite messages);
  - in a view built for each request, leaving the record whole.
- **What a view is:**
  - a function of the state;
  - a function of the messages;
  - a stateful object.
- **Techniques**, from cheap and deterministic to expensive and random:
  - cap each tool result;
  - clear old tool results;
  - drop old turns (a sliding window);
  - better tools, which return less;
  - compaction: a model summarises the older history;
  - offload and retrieve (deferred to M9).
- **Where a summary lives:**
  - it replaces the history;
  - a recorded event, shown in place of what it covers.
- **When to compact:**
  - a character estimate;
  - a tokenizer;
  - the last request's measured `input_tokens`.
- **If the summary call fails:** go on without compacting, or fail the turn
  after retries.

## Decision

**Views (core, `context.py`):**
- `View = Callable[[Sequence[Message]], list[Message]]`, a pure function from
  the messages to what is sent. `Agent(..., view=everything)` keeps the old
  behaviour by default.
- `clear_old_results(keep=3, min_chars=1_000)`:
  - results of steps older than the newest `keep` become
    `[cleared to save context: N characters]`;
  - a step is one assistant message with tool calls, with all its results, so
    the model always sees everything it just asked for;
  - results under `min_chars` stay: a file list or an error costs little and
    keeps the model oriented;
  - the note asks for nothing.
- `cap_results(max_chars)`: a longer result keeps its start and end, with a
  note of how much was cut in between.
- `chain(*views)` applies views in order.

**Tools are part of the context (examples, `workspace.py`):**
- `list_files(path="")` takes a folder, as models call it.
- `search_files(pattern, path="")` returns matching lines as `path:line: text`,
  at most 50, then "search for something narrower". It is offered separately
  from `tools()`, because the M7 trifecta labels only `read_file`.

**Compaction (core):**
- Events:
  - `CompactionStarted(through)`;
  - `ContextCompacted(through, summary, usage)`;
  - `CompactionFailed(through, error_type, message, status_code, retryable, retry_after)`.
- State:
  - `fold` keeps `summary`, `summarized` (= `through`) and `last_input_tokens`
    (from each finished call, 0 after a compaction);
  - the history keeps everything;
  - the summary's usage counts toward the turn and the session.
- `compacted(state)` is what the view receives:
  - a `UserMessage` with the summary;
  - then the current turn's message word for word, if the summary covers it;
  - then `history[summarized:]` and `pending`.
- `Agent(..., compaction=Compaction(threshold, keep=2))`. Before a model call,
  `Compaction.due(state)` returns where to summarise up to, or `None`. A
  compaction is due when:
  - the last request measured more than `threshold` input tokens;
  - there are more than `keep` steps;
  - the newest `keep` steps start after what is already summarised.
- The summary request:
  - one `UserMessage` with no tools, sent with `SUMMARY_SYSTEM`;
  - `SUMMARY_PROMPT`, then the earlier summary, then a plain-text
    `transcript()` of `history[summarized:through]`;
  - the new summary replaces the earlier one (a rolling summary).
- **Failure:**
  - an empty summary is a retryable `ModelError`;
  - every failure is recorded as `CompactionFailed`, then retried by the same
    `RetryPolicy` as model calls (a shared `_attempts` loop);
  - when retries run out, the turn fails.
- `_check_compaction` refuses an event while tool calls are still to run,
  after the answer, outside `summarized < through <= len(history)`, or with
  `through` on a tool result.
- **Replay and cost:**
  - `replay_model` scripts `ContextCompacted` as a response and
    `CompactionFailed` as a `ModelError`, at their places in the log;
  - `cost_of` counts summary calls in `model_calls`, `failed_calls` and
    `tokens`, and adds `Cost.compactions`.

**The Groq provider:** `tool_use_failed` and `output_parse_failed` (HTTP 400)
are retryable. The model sampled output Groq couldn't use, and sampling again
may work. The code is shown in the error message.

**Evals (examples, `context_evals.py`):**
- `--keep`, `--cap`, `--notes`, `--search`, `--latency`, `--compact N`.
- The `latency` task asks for each day's highest latency:
  - every file holds a fact, and search can't answer it;
  - the answer key is computed from the files;
  - there is one check per day, which needs the day and its value on the same
    line, because days share values.
- Each run prints its input tokens per call, its summaries with the days whose
  facts they still carry, the path of a failed run, and a failed run's whole
  answer.

## Reasoning

- **The record and the context are different things.** The log and the
  history are what happened. `/trace`, replay, evals and the M7 policy need all
  of it. The context is a choice made for one request, and it can leave things
  out only because nothing is lost.
- **A view is pure, so it is never recorded.** The same messages give the same
  view, so restoring a log recomputes it. This is the M7 rule again: record
  only what can't be recomputed.
- **A view takes messages, not the state.** It needs nothing else, and views
  compose with `chain`. The state-dependent part (the summary) is
  `compacted(state)`, which runs before any view.
- **A summary can't be recomputed, so it is an event.** It comes from a random
  model call. Replay must reuse it instead of asking again, and resume must
  find it.
- **Started before acting.** A crash during the summary call leaves only
  `CompactionStarted`. The state says "not compacted", so resume compacts
  again. Only tokens are lost.
- **Fail the turn when the summary can't be written.** Going on without it
  would send a request that is probably too large, and fail less clearly.
- **An empty summary is a failure.** gpt-oss sometimes answers with empty
  text. Accepting it would erase what the summary stands for.
- **Trigger on a measurement.** The last request's `input_tokens` is exact and
  free. Characters ÷ 4 was off by about 40% for these logs, and a tokenizer
  would be a provider-specific dependency.
- **Keep whole steps.** `through` is always where a step starts, so a tool
  result is never separated from its call, which providers refuse.
- **Show the instruction word for word.** The current turn's message is what
  the agent is carrying out. A paraphrase could change it.
- **The summary request is plain text with no tools.** Every provider accepts
  it, and the model can't answer with a tool call instead of a summary.
- **Taint needs nothing new.** The policy decides on the full history, so a
  read that was summarised still counts (D5).
- **Measure the control first.** A comparison means nothing if the task fails
  without the change.

## Consequences

**Views, needle task, gpt-oss-20b, 100-line files unless noted:**

| Setup | Tokens | Result |
|---|---|---|
| no view | 19,147, then 413 | dead at the 4th file |
| `--keep 2` | 48,609 | fail: re-read day-01 three times |
| `--keep 2 --notes` | 53,144 | fail: no notes written |
| `--search`, 400-line files | 585 | pass, in 2 calls |

- **Clearing loses conclusions.** gpt-oss writes no text next to its tool
  calls, and its reasoning isn't sent back. Once a result was cleared, nothing
  said what it had found, so the model read the file again.
- **Asking for notes didn't work** with this model. A `note()` tool would make
  writing them a tool call (M9).
- **The earlier note "Call … again" caused re-read loops.** A note that asks
  the model to do something is an instruction.
- **The largest saving came from a tool.** `search_files` was about 40×
  cheaper than the baseline on 13× more data. That is search's best case: an
  exact string to find.

**Compaction, latency task:**

| Model, files | Compaction | Result | Tokens in/out | Largest request |
|---|---|---|---|---|
| 20b, 30 lines | none | 0/3 graded, 1 error | — | 5,602 |
| 120b, 30 lines | none | 2/2 | 59,956 / 5,590 | 5,674 |
| 120b, 30 lines | above 2,000 | 2/2, 4 summaries per run | 47,747 / 9,863 | 2,606 |
| 120b, 100 lines | above 5,000 | 1/1, 3 summaries | 62,237 / 4,394 | 7,117 |

- **The control failed with 20b.** It stopped after day 6 in 2 of 3 graded runs, and
  misread day 4 (378, the second-highest, for 381). It had nothing to do with
  context: the requests were under 6k tokens. gpt-oss-120b passed it.
- **No telephone game observed.** Day 1 went through up to three
  re-summaries, and every summary kept every earlier fact, in all 3 compacted
  runs. That is a small sample, with the prompt line "Keep every fact from an
  earlier summary", which wasn't tested without it.
- **The context stays bounded,** at about 2k tokens per request with a 2,000
  threshold, however many files were read.
- **Fewer tokens in total, more of them output.** −20% input, +76% output: the
  summaries are written, with hidden reasoning. Output tokens usually cost more
  on paid tiers.
- **Compaction pays when the summary is much smaller than what it replaces.**
  At 30 lines, a summary (about 1,400 characters) was nearly the size of one
  file (1,600). At 100 lines, one summary of about 1,400 characters stood in
  for six files of about 5,400 each.
- **Largest request ≈ threshold + the largest step.** The trigger measures the
  last request, so the next one can grow by a whole step before compaction
  runs. The threshold of 5,000 gave 7,117, 883 tokens under the 8,000 limit. A
  step larger than (limit − threshold) would fail with a 413 before compaction
  could run.
- **The summary request isn't shortened.** It holds the raw transcript of
  everything since the last summary, with no view applied. If that is larger
  than the provider accepts, the summary call fails, and so does the turn.
- **A truncated summary is accepted.** `stop_reason == "max_tokens"` isn't
  checked; only an empty one is refused.
- **Failed summary calls report no tokens,** like failed model calls. The cost
  is a lower bound.
- **Replay needs the same `Compaction`.** It isn't recorded in
  `SessionStarted`, so a replay with different settings serves a summary as a
  step's answer and diverges silently. A test pins this.
- **Compaction is in the evals only.** `chat` has no `--compact` flag yet.
- **A fake model encodes our assumptions.** `Methodical` treated "I can see I
  called it" as "done". The real model read again anyway. Fakes test the
  mechanism, not the model's behaviour.
- **The free tier shaped the samples.** Runs of 1–2 repeats, chosen to fit
  8,000 tokens per minute and 200,000 per day. About half of all calls failed
  with retried errors, most likely 429s.
- **Prompt caching wasn't measured.** Clearing changes the start of the
  request on every step and breaks a cached prefix; compaction changes it once
  per compaction.

## Revisit when

- **A single step can be larger than (limit − threshold)** → count the next
  request before sending (a tokenizer matching the provider), or cap results
  so one step's growth is bounded.
- **The summary request is too large** → summarise in chunks, or cap the
  transcript.
- **Facts are lost across rolling summaries** → test without the "keep every
  fact" line; then append summaries instead of replacing, copy structured notes
  forward, or rebuild a summary from the record, which is still whole.
- **Replays diverge** → record the `Compaction` settings in `SessionStarted`
  and check them on replay and restore.
- **Output tokens dominate the cost** → a cheaper summarising model, or a
  smaller summary prompt.
- **Long chat sessions need it** → `chat --compact`.
- **A summary or a note leaves the session** (M9 memory) → it carries the taint
  labels of what it summarised (ADR-0008).
- **Models must keep their own conclusions** → a `note()` tool, or offload and
  retrieve (M9).
- **Prompt caching becomes available and matters** → measure clearing against
  compaction on cached tokens.
