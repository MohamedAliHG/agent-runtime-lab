# ADR-0001: Language, tooling, and execution model

Status: accepted (2026-10-09)

## Context

We need a language and toolchain for an educational agent runtime. Priorities:
readable code, a strong LLM/agent ecosystem to study, low tooling friction, and
explicit behavior. The system Python here is 3.8, which lacks modern typing
syntax and newer asyncio features.

## Options considered

- **Language:** Python vs. TypeScript vs. Go. Python has the largest
  agent/LLM ecosystem and research code to learn from; Go would teach
  concurrency well but slows iteration on agent ideas.
- **Environment tool:** uv vs. pip+venv vs. Poetry. uv manages Python versions,
  virtualenvs, and a lockfile in one fast tool.
- **Execution model:** async from day one vs. sync first.

## Decision

- Python 3.12, managed by uv, `src/` layout, pytest, ruff.
- **Synchronous code until concurrency is a real need** (expected around M8:
  multiple agents or parallel tool calls).

## Reasoning

- `src/` layout forces tests to import the installed package rather than
  whatever is in the working directory.
- Async adds "function colouring" (async infects every caller) and new failure
  modes. With one agent making one blocking call, it buys nothing. Converting a
  small codebase later is cheap, and doing that conversion is itself a lesson
  in why async exists.

## Consequences

- Early code is simple and easy to step through in a debugger.
- One agent blocks while waiting on the model; nothing else can run meanwhile.
- A sync→async migration will touch the model provider and agent loop.

## Revisit when

- We need two or more agents or tool calls to make progress concurrently.
- A blocking call (model, tool, network) stalls work we care about.
