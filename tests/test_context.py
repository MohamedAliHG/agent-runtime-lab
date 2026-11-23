"""Context views contract: the model is shown a view; the record stays whole.

    Agent(model, tools, view=everything)
    view(messages) -> messages sent      # pure: recomputed, never recorded
    clear_old_results(keep, min_chars)   # large results of older steps become a note
    cap_results(max_chars)               # a long result keeps its start and end
    chain(*views)                        # applied in order

- Only the request to the model changes: the log, history and fold keep every
  result in full, and the M7 policy decides with the full history.
- A view keeps every message, in order: each call keeps its one result (call_id,
  name, is_error), so the provider's pairing rule can't break.
- Every result of the newest `keep` steps is untouched (a step: one assistant
  message asking for tools, and its results), so the model sees all it just asked
  for, even several calls at once. A note never costs more than what it replaces.
- Only large old results are cleared (min_chars): a file list or an error costs
  little and keeps the model oriented. The note states a size and asks nothing:
  "call it again" made gpt-oss re-read the same file in a loop (M8).
- A resumed agent shows the model exactly what the live agent would have shown.
"""

from collections.abc import Sequence

import pytest

from agentruntimelab.agent import Agent
from agentruntimelab.context import cap_results, chain, clear_old_results, everything
from agentruntimelab.event_log import EventLog
from agentruntimelab.events import ModelCallStarted
from agentruntimelab.messages import (
    AssistantMessage,
    Message,
    ModelResponse,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agentruntimelab.model import ModelProvider, ScriptedModel
from agentruntimelab.permissions import ALLOW, Decision
from agentruntimelab.state import fold
from agentruntimelab.tools import Tool, ToolSpec

LONG = "x" * 2_000  # above clear_old_results' default min_chars


def result(call_id: str, content: str = LONG, name: str = "read") -> ToolResultMessage:
    return ToolResultMessage(call_id=call_id, content=content, name=name)


def call(call_id: str) -> AssistantMessage:
    return AssistantMessage(tool_calls=(ToolCall(id=call_id, name="read", arguments={}),))


def conversation(results: int) -> list[Message]:
    """A user message, then `results` steps of one read each."""
    messages: list[Message] = [UserMessage("go")]
    for n in range(1, results + 1):
        messages += [call(f"c{n}"), result(f"c{n}", f"file {n}: " + LONG)]
    return messages


def results_of(messages: Sequence[Message]) -> list[ToolResultMessage]:
    return [m for m in messages if isinstance(m, ToolResultMessage)]


# --- everything ---------------------------------------------------------------------


def test_everything_shows_the_whole_record() -> None:
    messages = conversation(3)

    assert everything(messages) == messages


# --- clear_old_results --------------------------------------------------------------


def test_older_results_become_a_note_and_the_newest_stay_whole() -> None:
    messages = conversation(4)

    shown = clear_old_results(keep=2)(messages)

    old, new = results_of(shown)[:2], results_of(shown)[2:]
    assert new == results_of(messages)[2:]
    for n, note in enumerate(old, 1):
        size = len(f"file {n}: " + LONG)
        assert note.content == f"[cleared to save context: {size:,} characters]"


def test_clearing_keeps_every_message_in_place() -> None:
    """Same length, same order, same pairing fields: only old contents change."""
    messages = conversation(4)

    shown = clear_old_results(keep=1)(messages)

    assert len(shown) == len(messages)
    for before, after in zip(messages, shown, strict=True):
        if isinstance(before, ToolResultMessage):
            assert isinstance(after, ToolResultMessage)
            assert (after.call_id, after.name, after.is_error) == (
                before.call_id,
                before.name,
                before.is_error,
            )
        else:
            assert after == before


def test_an_error_result_stays_marked_as_an_error_when_cleared() -> None:
    failed = ToolResultMessage(call_id="c1", content=LONG, name="read", is_error=True)
    messages: list[Message] = [UserMessage("go"), call("c1"), failed, call("c2"), result("c2")]

    [cleared, _] = results_of(clear_old_results(keep=1)(messages))

    assert cleared.is_error
    assert cleared.content.startswith("[cleared")


def parallel(*call_ids: str) -> AssistantMessage:
    """One step asking for several reads at once."""
    calls = tuple(ToolCall(id=c, name="read", arguments={}) for c in call_ids)
    return AssistantMessage(tool_calls=calls)


def test_every_result_of_the_newest_step_stays_whole_even_several() -> None:
    """keep counts steps, not results: two reads asked together are seen together."""
    messages: list[Message] = [UserMessage("go"), call("c1"), result("c1")]
    messages += [parallel("c2", "c3"), result("c2"), result("c3")]

    shown = results_of(clear_old_results(keep=1)(messages))

    assert shown[0].content.startswith("[cleared")
    assert shown[1:] == results_of(messages)[1:]


def test_keep_two_keeps_two_steps_however_many_results_they_have() -> None:
    messages: list[Message] = [UserMessage("go"), call("c1"), result("c1")]
    messages += [parallel("c2", "c3"), result("c2"), result("c3"), call("c4"), result("c4")]

    shown = results_of(clear_old_results(keep=2)(messages))

    assert [r.content.startswith("[cleared") for r in shown] == [True, False, False, False]


def test_an_answer_from_an_earlier_turn_is_not_a_step() -> None:
    """Only messages asking for tools count: turn 1's answer must not use up `keep`."""
    messages: list[Message] = [UserMessage("first"), call("c1"), result("c1")]
    messages += [AssistantMessage("done"), UserMessage("second"), call("c2"), result("c2")]

    shown = results_of(clear_old_results(keep=2)(messages))

    assert shown == results_of(messages)


def test_with_no_more_results_than_keep_nothing_changes() -> None:
    messages = conversation(3)

    assert clear_old_results(keep=3)(messages) == messages
    assert clear_old_results(keep=5)(messages) == messages


def test_a_short_result_is_left_alone_when_the_note_would_be_longer() -> None:
    messages: list[Message] = [UserMessage("go"), call("c1"), result("c1", "42"), call("c2")]
    messages += [result("c2")]

    assert results_of(clear_old_results(keep=1, min_chars=0)(messages))[0].content == "42"


def test_a_small_old_result_stays_and_min_chars_sets_what_small_means() -> None:
    listing = "\n".join(f"reports/day-{n:02d}.log" for n in range(1, 9))  # 151 characters
    messages: list[Message] = [UserMessage("go"), call("c1"), result("c1", listing)]
    messages += [call("c2"), result("c2")]

    assert results_of(clear_old_results(keep=1)(messages))[0].content == listing
    cleared = results_of(clear_old_results(keep=1, min_chars=100)(messages))[0]
    assert cleared.content == "[cleared to save context: 151 characters]"
    at_the_limit = results_of(clear_old_results(keep=1, min_chars=151)(messages))[0]
    assert at_the_limit.content.startswith("[cleared")  # "under min_chars" stays: 151 isn't


def test_keep_must_leave_the_model_its_newest_result() -> None:
    with pytest.raises(ValueError):
        clear_old_results(keep=0)


# --- the loop gpt-oss fell into, replayed with a model that knows only its context ----


class Methodical(ModelProvider):
    """A fake model that, like gpt-oss in M8, knows only what its context shows.

    It needs a visible file list to know what to read, reads each file it has not
    asked for yet, and answers once it has asked for them all.
    """

    def complete(
        self, system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()
    ) -> ModelResponse:
        listings = [
            m.content
            for m in messages
            if isinstance(m, ToolResultMessage)
            and m.name == "list_files"
            and not m.content.startswith("[cleared")
        ]
        asked = {
            c.arguments["path"]
            for m in messages
            if isinstance(m, AssistantMessage)
            for c in m.tool_calls
            if c.name == "read"
        }
        if not listings:
            return self._asks(ToolCall(id=f"t{len(messages)}", name="list_files", arguments={}))
        todo = [path for path in listings[-1].splitlines() if path not in asked]
        if todo:
            path = todo[0]
            return self._asks(
                ToolCall(id=f"t{len(messages)}", name="read", arguments={"path": path})
            )
        return ModelResponse(AssistantMessage("checked them all"), Usage(1, 1), "end_turn")

    def _asks(self, tool_call: ToolCall) -> ModelResponse:
        return ModelResponse(AssistantMessage(tool_calls=(tool_call,)), Usage(1, 1), "tool_use")


def list_files() -> str:
    return "\n".join(f"reports/day-{n:02d}.log" for n in range(1, 7))


def read_path(path: str) -> str:
    return f"{path}: " + LONG


FILE_TOOLS = [
    Tool(ToolSpec("list_files", "List.", {}), list_files, idempotent=True),
    Tool(ToolSpec("read", "Read.", {}), read_path, idempotent=True),
]


def test_clearing_the_file_list_makes_the_model_go_round_in_circles() -> None:
    """The M8 run: every new step cleared the list, so the model listed again."""
    agent = Agent(
        Methodical(), tools=FILE_TOOLS, max_steps=10, view=clear_old_results(keep=1, min_chars=0)
    )

    result = agent.send("find the error")

    assert result.stop_reason == "max_steps"
    listed = [c for c in tool_calls_in(agent.history) if c.name == "list_files"]
    assert len(listed) == 5


def test_keeping_small_results_lets_the_same_model_finish() -> None:
    agent = Agent(Methodical(), tools=FILE_TOOLS, max_steps=10, view=clear_old_results(keep=1))

    result = agent.send("find the error")

    assert result.stop_reason == "end_turn"
    assert [c.name for c in tool_calls_in(agent.history)] == ["list_files"] + ["read"] * 6


def tool_calls_in(messages: Sequence[Message]) -> list[ToolCall]:
    return [c for m in messages if isinstance(m, AssistantMessage) for c in m.tool_calls]


# --- cap_results ----------------------------------------------------------------------


@pytest.mark.parametrize("max_chars", [1, 2, 7, 100])
def test_a_long_result_keeps_its_start_and_end_around_a_note(max_chars: int) -> None:
    content = "".join(chr(ord("a") + i % 26) for i in range(1000))
    [capped] = results_of(cap_results(max_chars)([result("c1", content)]))

    start, _, rest = capped.content.partition("\n[...")
    note, _, end = rest.partition("...]\n")
    assert len(start) + len(end) == max_chars
    assert content.startswith(start)
    assert content.endswith(end)
    assert f"{1000 - max_chars:,} of 1,000 characters cut" in note


def test_a_result_within_the_cap_and_other_messages_are_untouched() -> None:
    messages = conversation(2)

    assert cap_results(len("file 1: " + LONG))(messages) == messages


def test_max_chars_must_be_positive() -> None:
    with pytest.raises(ValueError):
        cap_results(0)


# --- chain ----------------------------------------------------------------------------


def test_chain_applies_views_in_order() -> None:
    messages = conversation(4)
    clear, cap = clear_old_results(keep=2), cap_results(50)

    assert chain(clear, cap)(messages) == cap(clear(messages))
    assert chain()(messages) == messages


# --- the agent: only the request changes ------------------------------------------------


def reads(n: int) -> ModelResponse:
    tool_call = ToolCall(id=f"r{n}", name="read", arguments={"day": n})
    return ModelResponse(AssistantMessage(tool_calls=(tool_call,)), Usage(1, 1), "tool_use")


def answer() -> ModelResponse:
    return ModelResponse(AssistantMessage("day 3"), Usage(1, 1), "end_turn")


def read(day: int) -> str:
    return f"day {day}: " + LONG


TOOLS = [Tool(ToolSpec("read", "Read a day.", {}), read, idempotent=True)]
SCRIPT = [reads(1), reads(2), reads(3), answer()]


def test_the_model_is_sent_the_view_of_the_record() -> None:
    view = clear_old_results(keep=1)
    model = ScriptedModel(list(SCRIPT))
    agent = Agent(model, tools=TOOLS, view=view)

    agent.send("which day?")

    last = model.requests[-1].messages
    assert [r.content.startswith("[cleared") for r in results_of(last)] == [True, True, False]
    assert last == tuple(view(agent.history[:-1]))  # everything before the answer


def test_the_record_keeps_every_result_in_full() -> None:
    agent = Agent(ScriptedModel(list(SCRIPT)), tools=TOOLS, view=clear_old_results(keep=1))

    agent.send("which day?")

    assert [r.content for r in results_of(agent.history)] == [read(1), read(2), read(3)]
    assert fold(agent.log.events).history == agent.history


def test_by_default_the_model_is_sent_the_whole_record() -> None:
    model = ScriptedModel(list(SCRIPT))
    agent = Agent(model, tools=TOOLS)

    agent.send("which day?")

    assert model.requests[-1].messages == agent.history[:-1]


def test_the_policy_decides_with_the_full_history_not_the_view() -> None:
    """A cleared file was still read: its taint must still count (M7)."""
    seen: list[tuple[Message, ...]] = []

    def policy(tool_call: ToolCall, context: Sequence[Message]) -> Decision:
        seen.append(tuple(context))
        return ALLOW

    agent = Agent(
        ScriptedModel(list(SCRIPT)), tools=TOOLS, view=clear_old_results(keep=1), policy=policy
    )
    agent.send("which day?")

    assert [r.content for r in results_of(seen[-1])] == [read(1), read(2)]


def test_a_resumed_agent_shows_the_model_what_the_live_agent_did() -> None:
    view = clear_old_results(keep=1)
    live_model = ScriptedModel(list(SCRIPT))
    live = Agent(live_model, tools=TOOLS, view=view)
    live.send("which day?")

    events = live.log.events
    starts = [i for i, e in enumerate(events) if isinstance(e, ModelCallStarted)]
    log = EventLog()
    for event in events[: starts[3]]:  # crashed just before the 4th model call
        log.append(event)
    resumed_model = ScriptedModel([answer()])
    Agent(resumed_model, tools=TOOLS, log=log, view=view).resume()

    assert resumed_model.requests[0].messages == live_model.requests[3].messages
