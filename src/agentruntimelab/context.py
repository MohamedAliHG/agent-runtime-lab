"""Context views: what the model is shown on each call, built from the full record.

The log and the history keep everything. A view only shapes one request, and it is
a pure function of the messages, so it is recomputed, never recorded.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace

from agentruntimelab.messages import AssistantMessage, Message, ToolResultMessage, UserMessage
from agentruntimelab.state import AgentState

View = Callable[[Sequence[Message]], list[Message]]
SUMMARY_INTRO = "[A summary of the earlier conversation, written to save context]"


def compacted(state: AgentState) -> list[Message]:
    """The record as the model is shown it: a summary in place of what it covers."""
    if state.summary is None:
        return [*state.history, *state.pending]
    shown: list[Message] = [UserMessage(f"{SUMMARY_INTRO}\n{state.summary}")]
    if state.turn is not None and state.turn_start < state.summarized:
        shown.append(state.turn)  # the instruction being carried out, word for word
    return [*shown, *state.history[state.summarized :], *state.pending]


def everything(messages: Sequence[Message]) -> list[Message]:
    """The whole record, unchanged: the behaviour without a view."""
    return list(messages)


def clear_old_results(keep: int = 3, min_chars: int = 1_000) -> View:
    """Keep every result of the newest `keep` steps; older large results become a note.

    A step is one assistant message asking for tools, with its results: the model
    always sees everything it just asked for, even several calls at once. Results
    under `min_chars` stay: a file list or an error costs little and keeps the
    model oriented.
    """
    if keep < 1:
        raise ValueError("keep must be at least 1: the model must see the results it asked for")

    def view(messages: Sequence[Message]) -> list[Message]:
        steps = [
            i for i, m in enumerate(messages) if isinstance(m, AssistantMessage) and m.tool_calls
        ]
        if len(steps) <= keep:
            return list(messages)
        newest = steps[-keep]  # where the oldest step we keep begins
        return [_cleared(m, min_chars) if i < newest else m for i, m in enumerate(messages)]

    return view


def _cleared(message: Message, min_chars: int) -> Message:
    if not isinstance(message, ToolResultMessage) or len(message.content) < min_chars:
        return message
    note = f"[cleared to save context: {len(message.content):,} characters]"  # asks nothing
    if len(note) >= len(message.content):
        return message  # the note would cost more than the result
    return replace(message, content=note)


def cap_results(max_chars: int) -> View:
    """Cut every tool result longer than `max_chars` to its start and end, with a note."""
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")

    def view(messages: Sequence[Message]) -> list[Message]:
        return [_capped(m, max_chars) for m in messages]

    return view


def _capped(message: Message, max_chars: int) -> Message:
    if not isinstance(message, ToolResultMessage) or len(message.content) <= max_chars:
        return message
    content = message.content
    tail = max_chars // 2
    head = max_chars - tail
    note = (
        f"\n[... {len(content) - max_chars:,} of {len(content):,} characters cut "
        "to save context: ask for a smaller part if you need it ...]\n"
    )
    return replace(message, content=content[:head] + note + content[len(content) - tail :])


def chain(*views: View) -> View:
    """Apply views in order: chain(a, b)(messages) is b(a(messages))."""

    def view(messages: Sequence[Message]) -> list[Message]:
        shown = list(messages)
        for each in views:
            shown = each(shown)
        return shown

    return view
