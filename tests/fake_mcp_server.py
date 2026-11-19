"""A scripted MCP server for tests: real JSON-RPC over stdio, one behaviour per method.

    python fake_mcp_server.py [--version V] [--ignore-eof] [--pid-file PATH]

--version V      answer initialize with protocol version V instead of the requested one
--ignore-eof     keep running after stdin closes (a server that won't exit by itself)
--pid-file PATH  write the process id to PATH, so tests can check the process is gone

Methods besides initialize:
    test/echo      result = the params
    test/sleep     sleep params["seconds"], then reply
    test/exit      exit without replying (a server that dies mid-request)
    test/garbage   write a line that isn't JSON
    test/flood     send notifications forever, never reply
    test/error     reply with a JSON-RPC error
    test/chatty    send a notification and two requests to the client, read the
                   client's two answers, then reply with them
    test/received  the methods received so far, and the initialize params
    tools/list     the tools below, two per page (a cursor to the next page)
    tools/call     run one of them (an unknown name gets a JSON-RPC error)

"""

import json
import os
import sys
import time
from typing import Any

args = sys.argv[1:]
version = args[args.index("--version") + 1] if "--version" in args else None
if "--pid-file" in args:
    with open(args[args.index("--pid-file") + 1], "w") as pid_file:
        pid_file.write(str(os.getpid()))

NUMBERS = {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}
TOOLS: list[dict[str, Any]] = [
    {
        "name": "add",
        "description": "Add two numbers.",
        "inputSchema": NUMBERS,
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "shout",
        "description": "Upper-case a text.",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
        "annotations": {"idempotentHint": True},
    },
    {"name": "picture", "description": "A caption and an image.", "inputSchema": {}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {}},
    {
        "name": "crash",
        "description": "Kills the server mid-call.",
        "inputSchema": {},
        "annotations": {"destructiveHint": True},
    },
]

received: list[str] = []
initialize_params: dict[str, Any] = {}


def send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def reply(request_id: Any, result: dict[str, Any]) -> None:
    send({"jsonrpc": "2.0", "id": request_id, "result": result})


def text(content: str, is_error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": content}], "isError": is_error}


def call_tool(request_id: Any, name: str, arguments: dict[str, Any]) -> None:
    match name:
        case "add":
            reply(request_id, text(str(arguments["a"] + arguments["b"])))
        case "shout":
            reply(request_id, text(arguments["text"].upper()))
        case "picture":
            image = {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}
            reply(request_id, {"content": [{"type": "text", "text": "a cat"}, image]})
        case "fail":
            reply(request_id, text("it failed", is_error=True))
        case "crash":
            sys.exit(4)
        case _:
            error = {"code": -32602, "message": f"Unknown tool: {name}"}
            send({"jsonrpc": "2.0", "id": request_id, "error": error})


def read() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    return json.loads(line) if line else None


while (message := read()) is not None:
    method, request_id = message.get("method"), message.get("id")
    params = message.get("params", {})
    received.append(str(method))
    match method:
        case "initialize":
            initialize_params = params
            result: dict[str, Any] = {
                "protocolVersion": version or params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "1.0"},
            }
            reply(request_id, result)
        case "test/echo":
            reply(request_id, params)
        case "test/sleep":
            time.sleep(params["seconds"])
            reply(request_id, {"slept": params["seconds"]})
        case "test/exit":
            sys.exit(3)
        case "test/flood":
            while True:
                send({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}})
        case "test/garbage":
            sys.stdout.write("this is not json\n")
            sys.stdout.flush()
        case "test/error":
            error = {"code": -32000, "message": "it broke"}
            send({"jsonrpc": "2.0", "id": request_id, "error": error})
        case "test/chatty":
            send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"data": "busy"}})
            send({"jsonrpc": "2.0", "id": "s1", "method": "ping"})
            send({"jsonrpc": "2.0", "id": "s2", "method": "sampling/createMessage", "params": {}})
            reply(request_id, {"answers": [read(), read()]})
        case "tools/list":
            start = int(params.get("cursor", 0))
            page: dict[str, Any] = {"tools": TOOLS[start : start + 2]}
            if start + 2 < len(TOOLS):
                page["nextCursor"] = str(start + 2)
            reply(request_id, page)
        case "tools/call":
            call_tool(request_id, params["name"], params.get("arguments", {}))
        case "test/received":
            reply(request_id, {"methods": received, "initialize": initialize_params})
        case _ if request_id is not None:
            error = {"code": -32601, "message": "Method not found"}
            send({"jsonrpc": "2.0", "id": request_id, "error": error})


if "--ignore-eof" in args:
    time.sleep(30)
