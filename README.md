# agentruntimelab

An educational project: learning how serious agentic systems are engineered by
progressively building a modular, application-agnostic agent runtime.

The code is a means; the goal is understanding. Every component is introduced
only when a concrete problem motivates it. See:

- [docs/vision.md](docs/vision.md) — why this exists and what "done" looks like
- [docs/adr/](docs/adr/) — architecture decisions

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync            # creates .venv with Python 3.12 and dev tools
uv run pytest      # run the tests
uv run ruff check .
```
