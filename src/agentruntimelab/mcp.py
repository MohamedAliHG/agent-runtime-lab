"""MCP client: tools served by another process, over JSON-RPC on stdio.

The server is a child process. Each message is one line of JSON: we write requests
to its stdin and read its stdout until the response with our request's id arrives.
Synchronous, one request at a time (POSIX only: select() on a pipe).
"""

import json
import os
import select
import subprocess
import time
from collections.abc import Sequence
from types import TracebackType
from typing import IO, Any, Self

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
CLOSE_GRACE = 2.0


class McpError(Exception):
    """The server couldn't serve a request: a protocol error, no reply, or no server."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class McpServer:
    """A running MCP server prpcess and the JSON-RPC connection to it."""

    def __init__(self, process: subprocess.Popen[bytes], timeout: float) -> None:
        assert process.stdin is not None and process.stdout is not None
        self._process = process
        self._stdin: IO[bytes] = process.stdin
        self._stdout: IO[bytes] = process.stdout
        self._timeout = timeout
        self._buffer = b""
        self._next_id = 1
        self._closed = False
        self.info: dict[str, Any] = {}

    @classmethod
    def start(cls, command: Sequence[str], timeout: float = 30.0) -> Self:
        """Start the server and complete the handshake. Raises McpError if either fails."""
        try:
            process = subprocess.Popen(
                list(command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise McpError(f"can't start {command[0]!r}: {exc}") from exc
        server = cls(process, timeout)
        try:
            server._handshake()
        except BaseException:
            server.close()
            raise
        return server

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one request and wait for its result. Raises McpError."""
        request_id = self._next_id
        self._next_id += 1
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        deadline = time.monotonic() + self._timeout
        while True:
            message = self._receive(deadline)
            if "method" in message:  # sent by the server: a notification, or a request
                if "id" in message:
                    self._send(_answer(message))
                continue
            if message.get("id") != request_id:
                continue  # a late response to a request we stopped waiting for
            if "error" in message:
                error = message["error"]
                raise McpError(str(error.get("message")), code=error.get("code"))
            result = message.get("result")
            if not isinstance(result, dict):
                raise McpError(f"invalid response from the server: {message!r}")
            return result

    def close(self) -> None:
        """Close the server's input so it exits; kill it if it doesn't in time."""
        self._closed = True
        try:
            self._stdin.close()
        except OSError:
            pass
        try:
            self._process.wait(timeout=CLOSE_GRACE)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._stdout.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _handshake(self) -> None:
        params = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "agentruntimelab", "version": "0.1"},
        }
        result = self.request("initialize", params)
        version = result.get("protocolVersion")
        if version not in SUPPORTED_VERSIONS:
            raise McpError(f"the server speaks protocol version {version!r}, which we don't")
        self.info = result.get("serverInfo", {})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, message: dict[str, Any]) -> None:
        if self._closed:
            raise McpError("the server is not running")
        try:
            self._stdin.write(json.dumps(message).encode() + b"\n")
            self._stdin.flush()
        except OSError as exc:
            raise McpError("the server is not running") from exc

    def _receive(self, deadline: float) -> dict[str, Any]:
        line = self._read_line(deadline)
        try:
            message = json.loads(line)
        except ValueError as exc:
            raise McpError(f"invalid message from the server: {line[:200]!r}") from exc
        if not isinstance(message, dict):
            raise McpError(f"invalid message from the server: {line[:200]!r}")
        return message

    def _read_line(self, deadline: float) -> bytes:
        """The next line from the server, waiting until deadline at most."""
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._stdout], [], [], remaining)[0]:
                raise McpError(f"no reply within {self._timeout}s")
            chunk = os.read(self._stdout.fileno(), 65536)
            if not chunk:
                raise McpError("the server closed its output (it exited or crashed)")
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line


def _answer(request: dict[str, Any]) -> dict[str, Any]:
    """Our reply to a request the server sent us: we only answer ping."""
    if request["method"] == "ping":
        return {"jsonrpc": "2.0", "id": request["id"], "result": {}}
    error = {"code": -32601, "message": f"method not supported: {request['method']}"}
    return {"jsonrpc": "2.0", "id": request["id"], "error": error}
