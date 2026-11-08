"""Chat with an Agent backed by Groq.

Usage:
    export GROQ_API_KEY=...
    uv run python examples/chat.py          # optional: GROQ_MODEL=...
"""

import os
import sys

from agentruntimelab.agent import Agent
from agentruntimelab.model import ModelError
from agentruntimelab.providers.groq import GroqProvider

DEFAULT_MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are a concise, helpful assistant."


def main() -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
    agent = Agent(GroqProvider(api_key=api_key, model=model), system_prompt=SYSTEM_PROMPT)
    print(f"Chatting with {model}. Ctrl-D or /quit to exit.\n")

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
        before = agent.total_usage
        try:
            result = agent.send(text)
        except ModelError as exc:
            print(f"Error: {exc}")
            continue
        after = agent.total_usage
        print(f"Agent: {result.text}")
        if result.stop_reason != "end_turn":
            print(f"  [turn stopped due to {result.stop_reason}]")
        print(
            f"  [turn: in={after.input_tokens - before.input_tokens} "
            f"out={after.output_tokens - before.output_tokens} | "
            f"total: in={after.input_tokens} out={after.output_tokens} | "
            f"history: {len(agent.history)} messages]\n"
        )


if __name__ == "__main__":
    main()
