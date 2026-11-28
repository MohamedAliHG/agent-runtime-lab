"""Context views: what the model is shown on each call, built from the full record.

The log and the history keep everything. A view only shapes one request, and it is
a pure function of the messages, so it is recomputed, never recorded.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from agentruntimelab.memory import Memory
from agentruntimelab.messages import AssistantMessage, Message, ToolResultMessage, UserMessage
from agentruntimelab.state import AgentState

View = Callable[[Sequence[Message]], list[Message]]
SUMMARY_INTRO = "[A summary of the earlier conversation, written to save context]"
SUMMARY_SYSTEM = "You summarize an agent's work so far, so that it can go on with less context."
SUMMARY_PROMPT = (
    "Summarise the work below for the agent that will continue it: the task, every fact "
    "found (file names, numbers, times), what has been ruled out, and what is left to do. "
    "Keep every fact from an earlier summary. Write only the summary."
)

MEMORY_INTRO = "[Facts saved in earlier sessions]"


@dataclass(frozen=True)
class Compaction:
    """When to summarise: once a request measured more than `threshold` input tokens."""

    threshold: int
    keep: int = 2  # the newest steps word for word

    def __post_init__(self) -> None:
        if self.threshold < 1 or self.keep < 1:
            raise ValueError("threshold and keep must be at least 1")

    def due(self, state: AgentState) -> int | None:
        """How far to summarize (history[:through]) if it's time to; None if not."""
        if state.last_input_tokens <= self.threshold:
            return None
        steps = [
            i
            for i, m in enumerate(state.history)
            if isinstance(m, AssistantMessage) and m.tool_calls
        ]
        if len(steps) <= self.keep:
            return None
        through = steps[-self.keep]  # where the oldest step we keep begins
        return through if through > state.summarized else None


def summary_request(state: AgentState, through: int) -> list[Message]:
    """One message asking for a summary of history[:through], carrying any earlier one."""
    parts = [SUMMARY_PROMPT]
    if state.summary is not None:
        parts.append(f"{SUMMARY_INTRO}\n{state.summary}")
    parts.append(transcript(state.history[state.summarized : through]))
    return [UserMessage("\n\n".join(parts))]


def transcript(messages: Sequence[Message]) -> str:
    """Messages as plain text: any provider takes it, and it offers no tool to call."""
    lines = []
    for message in messages:
        match message:
            case UserMessage(content=text):
                lines.append(f"[user] {text}")
            case AssistantMessage(content=text, tool_calls=calls):
                if text:
                    lines.append(f"[assistant] {text}")
                for call in calls:
                    arguments = ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())
                    lines.append(f"[assistant calls] {call.name}({arguments})")
            case ToolResultMessage(name=name, content=text, is_error=is_error):
                lines.append(f"[{name} {'error' if is_error else 'result'}] {text}")
    return "\n".join(lines)


def compacted(state: AgentState) -> list[Message]:
    """The record as the model is shown it: memories first, a summary for what it covers."""
    shown: list[Message] = [memory_message(state.memories)] if state.memories else []
    if state.summary is None:
        return [*shown, *state.history, *state.pending]
    shown.append(UserMessage(f"{SUMMARY_INTRO}\n{state.summary}"))
    if state.turn is not None and state.turn_start < state.summarized:
        shown.append(state.turn)  # the instruction being carried out, word for word
    return [*shown, *state.history[state.summarized :], *state.pending]


def memory_message(memories: Sequence[Memory]) -> UserMessage:
    """Memories as the model is shown them, with their ids (forget needs them)."""
    lines = [f"{memory.id}: {memory.text}" for memory in memories]
    return UserMessage("\n".join([MEMORY_INTRO, *lines]))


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
