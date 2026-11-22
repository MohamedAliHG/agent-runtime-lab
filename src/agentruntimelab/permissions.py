"""Permissions: code decides whether a tool call the model asked for may run."""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from agentruntimelab.messages import Message, ToolCall


@dataclass(frozen=True)
class Decision:
    """What the policy says about one call; the reason goes to the person or the model."""

    action: Literal["allow", "deny", "ask"]
    reason: str = ""


ALLOW = Decision("allow")

# code: (call, everything in the context so far) -> decision; same inputs, same decision
Policy = Callable[[ToolCall, Sequence[Message]], Decision]
Approver = Callable[[ToolCall, str], bool]  # a person: (call, reason) -> yes?


def allow_all(call: ToolCall, context: Sequence[Message]) -> Decision:
    """Every call runs: the behaviour without permissions."""
    return ALLOW


def ask_unless_allowed(allowed: Collection[str]) -> Policy:
    """Tools named in `allowed` run, every other tool needs approval."""

    def policy(call: ToolCall, context: Sequence[Message]) -> Decision:
        if call.name in allowed:
            return ALLOW
        return Decision("ask", f"{call.name} is not in the allow list")

    return policy
