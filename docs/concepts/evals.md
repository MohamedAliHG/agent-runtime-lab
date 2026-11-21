# Evals: measuring a random system

## One run is one sample

The model is random, and an agent amplifies that randomness: a different first
step leads to a different path. The same task can pass, fail, or cost three
times as much on the next run. So the question is never "did it pass?" but
"how often does it pass, and how sure are we?".

In this project: `run_suite` runs each task `repeats` times, each with a fresh
agent, and `summarize` counts the runs per task.

## Pass, fail, error

| Outcome | Meaning | Counts in the pass rate? |
|---|---|---|
| pass | every check holds | yes |
| fail | the agent did something a check rejects | yes |
| error | the *measurement* broke: the API refused, or a check raised | no |

An error says nothing about the agent, so it is left out of the rate. It still
cost tokens, so it is counted in the cost.

## Outcome checks and trajectory checks

- **Outcome:** is the answer right? (`mentions_number(8381020.5)`)
- **Trajectory:** did the agent work the right way? (`called("multiply")`,
  `called("get_current_time", timezone="Asia/Tokyo")`, no tool for a trivia
  question)

A correct answer reached the wrong way (arithmetic done in its head, when a
tool was required) passes an outcome check and fails a trajectory check. Some
tasks can only be checked by trajectory: the time in Tokyo changes every
second, but the call that fetches it doesn't.

## Checks are code, and code has bugs

- **False negative:** the agent was right, and the check said wrong. Our first
  real run scored `multiply` 2/5 when the agent was right 5/5: the answers used
  narrow no-break spaces (`8 381 020.5`) and LaTeX (`8{,}381{,}020.5`).
- **False positive:** the agent was wrong, and the check said right. A relative
  tolerance of `1e-6` accepted `8,381,020` for `8,381,020.5`.

Read the FAIL lines before reading the numbers. Ask, for each one: was the
agent wrong, or the check?

## The interval: how much luck could explain

4 passes out of 5 does not mean 80%. Many true pass rates can produce it: a
50% agent scores 4/5 or better 19% of the time. The **Wilson 95% interval** is the range of
true rates for which the result we saw would not be a fluke:

| Seen | Interval |
|---|---|
| 4/5 | 38%–96% |
| 5/5 | 57%–100% |
| 16/20 | 58%–92% |
| 80/100 | 71%–87% |

- Halving the width costs about 4× the runs.
- Two configurations whose intervals overlap heavily can't be told apart yet.
- The interval covers *luck only*. A check that is wrong every time moves the
  number and the interval together, and no amount of runs reveals it.

**The ceiling:** a task that always passes can't show an improvement, only a
regression. Keep some tasks hard enough to fail sometimes.

## Cost is measured too, and is random too

`cost_of(events)` counts model calls (retries included), failed calls, tool
calls and tokens. It reads the events, so errored runs and retries count. In
our first measured run:

- output tokens for the same task ranged from 305 to 765 (reasoning length
  varies);
- an extra step costs more than the one before, because every call re-sends
  the history;
- about 195 input tokens of every call were the system prompt and tool
  definitions;
- all the 429s fell on the tasks that ran last. Failures per task measured
  *position in the suite*, not the task: a confound.

A suite budget (`--max-tokens`) is the caller's choice, checked after each run:
a soft limit.

## What production systems add

- Saved runs, so checks can be changed and re-graded offline.
- Large task sets drawn from real traffic and real failures.
- LLM-as-judge for answers code can't check, calibrated against human labels.
- Statistical comparison between versions; evals in CI that block a release on
  a regression.
- Dashboards over time (Inspect, promptfoo, LangSmith, Braintrust).
- Pass^k: when *every* attempt must succeed, a 90% task passes 5 attempts in a
  row only 0.9⁵ ≈ 59% of the time.
