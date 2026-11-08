"""Chat with an Agent backed by Groq.

Usage:
    export GROQ_API_KEY=...
    uv run python examples/chat.py          # optional: GROQ_MODEL=...
"""

import os
import sys

from demo_tools import TOOLS

from agentruntimelab.agent import Agent, TurnResult
from agentruntimelab.messages import AssistantMessage, ToolResultMessage
from agentruntimelab.model import ModelError
from agentruntimelab.providers.groq import GroqProvider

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


def main() -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
    agent = Agent(
        GroqProvider(api_key=api_key, model=model), system_prompt=SYSTEM_PROMPT, tools=TOOLS
    )
    print(f"Chatting with {model}. Tools: {', '.join(t.spec.name for t in TOOLS)}.")
    print("Ctrl-D or /quit to exit.\n")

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

        try:
            result = agent.send(text)
        except ModelError as exc:
            print(f"Error: {exc}")
            continue

        print_turn(result)
        total = agent.total_usage
        print(
            f"  [turn: in={result.usage.input_tokens} out={result.usage.output_tokens} | "
            f"total: in={total.input_tokens} out={total.output_tokens} | "
            f"history: {len(agent.history)} messages]\n"
        )


if __name__ == "__main__":
    main()
