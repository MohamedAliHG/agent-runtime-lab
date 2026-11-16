"""Demo tools for examples/chat.py: application code, not part of the runtime."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agentruntimelab.tools import Tool, ToolSpec


def get_current_time(timezone: str = "UTC") -> str:
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(
            f"Unknown timezone {timezone!r}; use an IANA name like 'Europe/Paris'"
        ) from exc
    return datetime.now(zone).isoformat(timespec="seconds")


def multiply(a: float, b: float) -> str:
    # Model arguments are untrusted: convert explicitly so "abc" fails instead of repeating.
    return str(float(a) * float(b))


TOOLS = [
    Tool(
        spec=ToolSpec(
            name="get_current_time",
            description="Get the current time in a given timezone.",
            parameters={
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone name, e.g. 'Europe/Paris'. Defaults to UTC.",
                    }
                },
            },
        ),
        function=get_current_time,
        idempotent=True,
    ),
    Tool(
        spec=ToolSpec(
            name="multiply",
            description="Multiply two numbers exactly. Use it instead of mental arithmetic.",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        ),
        function=multiply,
        idempotent=True,
    ),
]
