# Vision

## Purpose

This project is a learning instrument. The deliverable is a deep, working
understanding of how agentic systems are engineered; the runtime is the vehicle.

## What we are building

A small, honest kernel for running agents — the loop, tools, state, memory,
communication — that applications are built *on top of*, never *into*.

Future applications (not decided, not built yet) might include an
AgentSociety-like simulation, a virtual organization, multi-agent research
systems. They are clients of the runtime. If building one forces a change to
the core, that change should teach us something about where the boundary belongs.

## Guiding ideas

- **Dependency direction matters more than feature count.** A core with three
  features and clean boundaries beats fifteen features that know about MQTT .
- **Problems before solutions.** Every abstraction, library, and piece of
  infrastructure must answer a problem we have actually hit.
- **Machine communication ≠ social communication.** A message bus between agent
  runtimes is infrastructure; Slack/email/a simulated forum are environments
  agents act in. MCP is a way to reach tools/resources, not the agent transport.
- **Observable and reproducible.** If we can't see what an agent did, or rerun
  it deterministically, we can't learn from it or improve it.

## Rough target shape (will evolve)

```
Applications
    ↓
Organization / Environment layer
    ↓
Agent API
    ↓
Agent harness / runtime
    ↓
Communication + Tools + Memory + State
    ↓
Infrastructure / model providers
(observability and evaluation cut across all layers)
```
