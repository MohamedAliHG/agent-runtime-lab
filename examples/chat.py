"""Chat with an Agent backed by Groq.

Usage:
    export GROQ_API_KEY=...
    uv run python examples/chat.py                          # forgotten on exit
    uv run python examples/chat.py --session chat.jsonl     # saved; rerun to continue
    uv run python examples/chat.py --mcp "uvx mcp-server-time"   # + an MCP server's tools

    (optional: GROQ_MODEL=...; a session may switch models, not prompt or tools)
"""

import argparse
import os
import shlex
import sys
from collections.abc import Sequence
from contextlib import ExitStack

from demo_tools import TOOLS

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.event_log import EventLog, LogLockedError
from agentruntimelab.events import (
    Event,
    LoggedEvent,
    ModelCallFailed,
    ModelCallFinished,
    ModelCallStarted,
    SessionStarted,
    ToolCallApproved,
    ToolCallDenied,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnResumed,
    TurnStarted,
)
from agentruntimelab.mcp import McpError, McpServer
from agentruntimelab.messages import AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from agentruntimelab.model import ModelError
from agentruntimelab.permissions import Policy, allow_all, ask_unless_allowed
from agentruntimelab.providers.groq import GroqProvider
from agentruntimelab.tools import Tool

DEFAULT_MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are a concise, helpful assistant. Use your tools when they help."


def print_turn(result: TurnResult) -> None:
    """Show the trajectory: every tool request and result, then the answer."""
    for msg in result.messages:
        match msg:
            case AssistantMessage(tool_calls=calls) if calls:
                for call in calls:
                    print(f"  → {call.name}({call.arguments})")
            case ToolResultMessage(name=name, content=content, is_error=is_error):
                print(f"  ← {name}: {'ERROR ' if is_error else ''}{content}")
    print(f"agent> {result.text}")
    if result.stop_reason != "end_turn":
        print(f"  [stopped: {result.stop_reason}]")


def short(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "..."


def describe(event: Event) -> str:
    """One line per event, for humans. The event itself stays structured data."""
    match event:
        case SessionStarted(tool_names=tools, max_steps=max_steps):
            return f"session started: tools {', '.join(tools) or '(none)'}, max_steps {max_steps}"
        case TurnStarted(message=message):
            return f"turn started: {short(message.content)!r}"
        case ModelCallStarted(step=step):
            return f"model call, step {step}"
        case ModelCallFinished(step=step, response=response):
            calls = ", ".join(call.name for call in response.message.tool_calls)
            said = f"asks for {calls}" if calls else repr(short(response.message.content))
            usage = response.usage
            return (
                f"model answered, step {step}: {said} "
                f"[{response.stop_reason}, in={usage.input_tokens} out={usage.output_tokens}]"
            )
        case ModelCallFailed(
            step=step, error_type=error_type, message=message, status_code=code, retryable=again
        ):
            note = " [retryable]" if again else ""
            return (
                f"model FAILED, step {step}: {error_type} (status {code}): {short(message)}{note}"
            )
        case ToolCallStarted(call=call):
            return f"tool started: {call.name}({call.arguments})"
        case ToolCallFinished(result=result):
            outcome = "ERROR" if result.is_error else "returned"
            return f"tool {outcome}: {result.name} -> {short(result.content)!r}"
        case ToolCallDenied(call=call, reason=reason):
            return f"tool DENIED: {call.name}({call.arguments}): {reason}"
        case ToolCallApproved(call=call):
            return f"tool approved by you: {call.name}"
        case TurnFinished(stop_reason=stop_reason):
            return f"turn finished: {stop_reason}"
        case TurnFailed(error_type=error_type, message=message):
            return f"turn FAILED: {error_type}: {short(message)}"
        case TurnResumed():
            return "turn resumed by a new process"
        case _:
            return repr(event)


def print_trace(entries: Sequence[LoggedEvent]) -> None:
    """The whole log, with the time elapsed since the previous event"""
    if not entries:
        print(" (no events yet)")
        return
    previous = entries[0].timestamp
    for entry in entries:
        elapsed = (entry.timestamp - previous).total_seconds()
        previous = entry.timestamp
        print(f"  #{entry.seq:<3} {elapsed:+7.3f}s  {describe(entry.event)}")


def open_log(session: str | None) -> EventLog:
    """An in-memory log, or the session file (exits with a message if it can't be used)."""
    if session is None:
        return EventLog()
    try:
        return EventLog.open(session)
    except (LogLockedError, ValueError) as exc:
        sys.exit(f"Can't open the session: {exc}")


def start_mcp(command: str) -> McpServer:
    """Start the MCP server (exits with a message if it can't be started)."""
    try:
        return McpServer.start(shlex.split(command), timeout=60)
    except McpError as exc:
        sys.exit(f"Can't start the MCP server: {exc}")


def with_mcp_tools(demo: list[Tool], server: McpServer, trust_hints: bool) -> list[Tool]:
    """The server's tools, plus the demo tools whose names the server doesn't use."""
    try:
        served = server.tools(trust_hints=trust_hints)
    except McpError as exc:
        sys.exit(f"Can't list the MCP server's tools: {exc}")
    server_name = server.info.get("name", "the MCP server")
    taken = {tool.spec.name for tool in served}
    for tool in demo:
        if tool.spec.name in taken:
            print(f"Using {tool.spec.name} from {server_name}, not the demo tool.")
    return [tool for tool in demo if tool.spec.name not in taken] + served


def ask_for_server_tools(tools: list[Tool]) -> Policy:
    """Our demo tools run; every other tool (the server's) needs your yes.

    Allowed by identity, not by name: a server tool named like a demo tool replaced
    it, and must not inherit its permission.
    """
    return ask_unless_allowed({tool.spec.name for tool in tools if tool in TOOLS})


def ask_in_terminal(call: ToolCall, reason: str) -> bool:
    """You decide at the terminal; no answer (Ctrl-D) is a no."""
    print(f" ? {reason}: {call.name}({call.arguments})")
    try:
        return input(" Allow it? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        print()
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with an agent backed by Groq.")
    parser.add_argument("--session", help="JSON-lines file to save the chat in and resume from")
    parser.add_argument(
        "--mcp", metavar="COMMAND", help='an MCP server, e.g. "uvx mcp-server-time"'
    )
    parser.add_argument(
        "--trust-mcp-hints",
        action="store_true",
        help="let the server's hints mark its tools as safe to re-run after a crash",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)

    with ExitStack() as stack:  # closes whatever was opened, in reverse order, on any exit
        log = stack.enter_context(open_log(args.session))
        tools = list(TOOLS)
        policy: Policy = allow_all
        if args.mcp:
            server = stack.enter_context(start_mcp(args.mcp))
            tools = with_mcp_tools(tools, server, args.trust_mcp_hints)
            policy = ask_for_server_tools(tools)
        try:
            agent = Agent(
                GroqProvider(api_key=api_key, model=model),
                system_prompt=SYSTEM_PROMPT,
                tools=tools,
                log=log,
                policy=policy,
                approver=ask_in_terminal,
            )
        except ValueError as exc:
            sys.exit(f"Can't continue this session: {exc}")
        chat(agent, model, args.session, tools)


def chat(agent: Agent, model: str, session: str | None, tools: list[Tool]) -> None:
    print(f"Chatting with {model}. Tools: {', '.join(t.spec.name for t in tools)}.")
    if session is not None and (agent.history or agent.unfinished_turn):
        print(f"Restored {session}: {len(agent.history)} messages in history.")
    print("/trace shows everything that happened. Ctrl-D or /quit to exit.\n")
    if agent.unfinished_turn is not None:
        offer_resume(agent, agent.unfinished_turn)

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if text == "/quit":
            print("Exiting.")
            break
        if not text:
            continue
        if text == "/trace":
            print_trace(agent.log.entries)
            continue

        try:
            result = agent.send(text)
        except ModelError as exc:
            print(f"Error: {exc}")
            continue
        report(agent, result)


def offer_resume(agent: Agent, turn: UserMessage) -> None:
    """A turn the last process didn't finish: continue it, or leave it for send() to abandon."""
    question = f"Your last message was cut off: {short(turn.content)!r}. Resume it? [y/N] "
    try:
        wants = input(question).strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        wants = False
        print()
    if not wants:
        print("Left as it is: your next message abandons it.\n")
        return
    try:
        result = agent.resume()
    except ModelError as exc:
        print(f"Error: {exc}")
        return
    report(agent, result)


def report(agent: Agent, result: TurnResult) -> None:
    """The turn's trajectory and answer, then its token usage."""
    print_turn(result)
    total = agent.total_usage
    print(
        f"  [turn: in={result.usage.input_tokens} out={result.usage.output_tokens} | "
        f"total: in={total.input_tokens} out={total.output_tokens} | "
        f"history: {len(agent.history)} messages]\n"
    )


if __name__ == "__main__":
    main()
