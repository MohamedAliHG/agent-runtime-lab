# ADR-0007: Retries, evals and budgets

Status: accepted (2026-11-21)

## Context

After M5 the agent worked, but we couldn't say *how well*. One run of a
random model is one sample: the probe passed a task once and failed it with a
429 the next time. Three gaps followed:

- **Transient failures ended turns.** A rate limit (Groq's free tier allows 30
  requests per minute) or a 503 failed the whole turn, although the same call
  would succeed seconds later. ADR-0005 postponed retries to this milestone.
- **No measurement.** There was no way to run a task many times, grade every
  run the same way, and tell a real difference from luck.
- **No accounting.** Nothing said what a run spent, retries were invisible, and
  nothing stopped a long suite from using up a daily quota.

## Options considered

- **Retries:**
  - where they live: in the provider, in the agent, or in a wrapper model;
  - who decides: the provider alone, or the provider reporting facts and a
    policy deciding;
  - the wait: fixed, exponential, or exponential with jitter.
- **Evals:**
  - a framework (Inspect, promptfoo, DeepEval) or our own small runner;
  - what an error is: a failure, or not a grade at all;
  - how to report a pass rate: a percentage, or with an interval.
- **Accounting:** `TurnResult.usage`, or counting from the event log.
- **Budgets:**
  - where they are enforced: in the agent (a hard per-turn limit), in
    `run_suite`, or in the caller;
  - what they count: tokens, calls, money, or time.

## Decision

**Retries (model calls only):**
- `ModelError` carries facts from the provider: `retryable` (429, 5xx, timeouts,
  network errors) and `retry_after` (the `Retry-After` header, in seconds).
- `RetryPolicy(max_attempts=4, base_delay=1.0, max_delay=30.0).delay(error,
  attempt)` decides:
  - `None` (give up) if the error isn't retryable or the attempts are used up;
  - the server's `retry_after`, or `None` if it is above `max_delay`;
  - otherwise full jitter: random in `[0, min(max_delay, base_delay * 2 ** (attempt - 1))]`.
- `Agent(..., retry=DEFAULT_RETRY, sleep=time.sleep)` retries inside
  `_call_model`:
  - every attempt is logged (`ModelCallStarted`, then `ModelCallFailed` with
    `retryable` and `retry_after`), and the failure is recorded *before*
    sleeping;
  - the attempt counter is local, and retries are not steps.
- Replay rebuilds recorded errors with their `retryable` and `retry_after`.

**Evals (`evals.py`):**
- `Task(name, prompt, checks)`: a check is a named `Callable[[TurnResult], bool]`.
- `run_suite(tasks, make_agent, repeats)` is a generator. It gives every run a
  fresh agent and yields each `RunResult` as it ends.
- A run's outcome:
  - **pass**: every check holds;
  - **fail**: some check doesn't (running out of steps included);
  - **error**: `send()` raised, or a check raised. The suite carries on, and
    Ctrl-C (a `BaseException`) stops it.
- Every check is always evaluated.
- `summarize(runs)` gives one `TaskSummary` per task: the pass rate is
  `passed / graded`, errors excluded, with a Wilson 95% `interval`.
- Trajectory checks: `tool_calls(result)` and `called(name, **arguments)`.
  Outcome checks that depend on the domain, such as reading numbers, stay in
  the application (`examples/evals.py`).

**Accounting and budgets:**
- `cost_of(events) -> Cost(tokens, model_calls, failed_calls, tool_calls)`,
  read from the events.
- `RunResult.cost` is computed from the run's events. `TaskSummary.cost` sums
  *all* runs, errors included.
- The suite budget is the caller's policy. `examples/evals.py --max-tokens N`
  checks after each run and stops the loop: a soft limit, which can overshoot
  by one run.

## Reasoning

- **Facts vs decisions.** Only the provider knows that a 429 can pass. Only the
  application knows how long it can wait. Keeping the two apart lets each be
  tested alone, and lets replay repeat the recorded decision.
- **Retries in the agent, not the provider.** The agent owns the log, so every
  attempt is evidence. A provider that retried silently would hide them.
- **Full jitter.** Clients that all wait the same fixed backoff retry together
  and hit the limit together again. Random waits spread them out.
- **Record the failure before sleeping.** A process killed during the wait
  leaves a log that `resume()` continues by calling the model again. The state
  machine needed no change: `step` advances only on `ModelCallFinished`.
- **Our own runner, not a framework.** The runner is under 200 lines and uses
  our `Agent`, events and `TurnResult` directly. A framework would hide the
  decisions this milestone is about: what an error is, how runs are counted,
  and what an interval means.
- **Errors are not failures.** A 401 or a broken check says nothing about the
  agent. Counting it as a failure would lower the pass rate for reasons
  unrelated to quality.
- **Evaluate every check.** Stopping at the first failing check would leave
  each check's own count incomplete.
- **An interval, not a percentage.** 4/5 is compatible with true rates from 38%
  to 96%. Wilson stays sensible at 0/n and n/n, where the textbook formula
  claims "exactly 100%, no uncertainty".
- **A generator.** The caller reports each run as it ends, can stop on a
  budget with `break`, and keeps the finished runs on Ctrl-C. A run is
  yielded only once it has finished, so none is cut in half.
- **Cost from events.** An errored run has no `TurnResult` but did spend
  tokens, and only the events show retries. It is the same single source of
  truth as M3 and M4.
- **Budget in the caller.** Stop on tokens, money, time or failures: which one
  is a choice of the application. Laziness already gives the caller control,
  so the core stays free of policy.

## Consequences

- **Rate limits and 5xx errors no longer end turns.** A daily limit, with a
  `Retry-After` above the cap, still fails at once instead of freezing.
- **A turn can take up to about `max_attempts × max_delay` longer**, and
  nothing in the report shows the waiting time.
- **Tool calls are never retried by the runtime.** Their side effects make the
  M4 question (did it act?) unavoidable.
- **The first real suite measured our check, not the agent.** `multiply`
  scored 2/5 because a correct answer was written as `8 381 020.5` (narrow
  no-break spaces) or in LaTeX. An interval only covers luck; it can't detect
  a check that is wrong every time. The rule: read the FAIL lines before the
  numbers.
- **"Failed calls" per task is confounded with position in the suite.** In
  the first measured run, 429s hit only the tasks that ran after the first
  minute.
- **The demo suite is at its ceiling (5/5 everywhere).** It catches regressions
  but cannot show improvements.
- **Runs live only in memory.** A changed check needs new model calls to
  re-grade answers that were already produced.
- **A broken tool is graded against the agent.** `execute_tool_call` turns a
  tool's exception into an error result for the model, which is right for the
  loop but makes a dead environment look like a bad agent. Checked with
  `mcp-server-time` (2026-11-21): after the server died, every later run was a
  **fail**, not an error. With only the `called(...)` check, these runs would
  even have **passed**, because the call was made. A check that tool results
  aren't errors is what showed it.
- **A fresh agent is not a fresh environment.** Tools shared across runs, such
  as one MCP server process, carry their state from run to run. That is
  harmless for a clock, and wrong for files or memory.
- **Accounting gaps:**
  - a failed call reports no tokens, so counts are a lower bound;
  - there are no times per run (`RunResult.events` has no timestamps);
  - tokens are not converted to money.
- **No hard budget inside a turn.** Only `max_steps` bounds a turn, and it
  counts calls, not tokens.

## Revisit when

- **Checks change often, or need to be re-graded on old answers** → save each
  run (task, check names, the run's log as JSONL), and re-grade offline from
  the saved results.
- **Prompts or models are compared** → harder tasks off the ceiling; more
  repeats; a two-proportion comparison instead of eyeballing overlapping
  intervals.
- **Tasks use tools with state or side effects** (files in M7) → a fresh
  environment per run (a temporary directory, a server started per run), and a
  way to report environment failures as errors, not fails.
- **Answers can't be checked with code** (summaries, tone) → an LLM-as-judge
  check, itself evaluated against human labels.
- **One turn can be expensive on its own** (long contexts, M8) → a per-turn
  token budget in the `Agent`, checked before each model call, with a new stop
  reason.
- **Latency matters** → time per run from timestamps (`LoggedEvent`), and a
  time budget.
- **Suites take too long** → run calls concurrently (M10), within the
  provider's rate limit.
- **Money matters** → a price table per model, outside the core.
