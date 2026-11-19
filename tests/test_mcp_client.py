"""MCP client contract: JSON-RPC with a server process over stdio.

    with McpServer.start(command, timeout=...) as server:
        server.info                          # serverInfo from the handshake
        server.request(method, params)       # -> result dict, or McpError

- start() runs the handshake: initialize (with the protocol version we speak),
  then the initialized notification. A server that fails it, or answers with a
  protocol version we don't support, is refused and its process stopped.
- request() returns the result of the response with its own id. On the way it
  skips the server's notifications, answers its requests (ping, or "not
  supported"), and drops late responses to requests it stopped waiting for.
- Every failure is an McpError: an error response (with its JSON-RPC code), no
  reply in time, a server that exited, a line that isn't JSON, a closed server.
  The client never hangs.
- close() ends the server process: by closing its input, or by killing it.

The tests run tests/fake_mcp_server.py, a real process speaking real JSON-RPC.
The last test talks to a real server (`uvx mcp-server-time`): opt-in, MCP_LIVE=1.
"""

import os
import sys
import time
from pathlib import Path

import pytest

from agentruntimelab import mcp
from agentruntimelab.mcp import McpError, McpServer

FAKE = Path(__file__).with_name("fake_mcp_server.py")


def fake(*flags: str) -> list[str]:
    return [sys.executable, str(FAKE), *flags]


def is_running(pid_file: Path) -> bool:
    try:
        os.kill(int(pid_file.read_text()), 0)  # signal 0: only checks the process exists
    except ProcessLookupError:
        return False
    return True


# --- the handshake ------------------------------------------------------------------


def test_start_completes_the_handshake() -> None:
    with McpServer.start(fake()) as server:
        received = server.request("test/received")

    assert server.info == {"name": "fake", "version": "1.0"}
    assert received["methods"] == ["initialize", "notifications/initialized", "test/received"]
    assert received["initialize"]["protocolVersion"] == "2025-06-18"
    assert received["initialize"]["clientInfo"]["name"] == "agentruntimelab"


def test_an_older_supported_protocol_version_is_accepted() -> None:
    with McpServer.start(fake("--version", "2025-03-26")) as server:
        assert server.request("test/echo", {"ok": True}) == {"ok": True}


def test_an_unsupported_protocol_version_is_refused_and_the_server_stopped(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "pid"

    with pytest.raises(McpError, match="1999-01-01"):
        McpServer.start(fake("--version", "1999-01-01", "--pid-file", str(pid_file)))

    assert not is_running(pid_file)


def test_a_command_that_cannot_start_raises_mcp_error() -> None:
    with pytest.raises(McpError):
        McpServer.start(["/no/such/mcp-server"])


def test_a_process_that_exits_during_the_handshake_raises_mcp_error_at_once() -> None:
    start = time.monotonic()
    with pytest.raises(McpError):
        McpServer.start([sys.executable, "-c", "pass"], timeout=10)

    assert time.monotonic() - start < 2


# --- requests and responses ---------------------------------------------------------


def test_a_request_returns_its_result() -> None:
    params = {"text": "2 × 3, café", "nested": {"list": [1, 2.5, None, True]}}

    with McpServer.start(fake()) as server:
        assert server.request("test/echo", params) == params


def test_requests_get_their_own_responses_one_after_another() -> None:
    with McpServer.start(fake()) as server:
        results = [server.request("test/echo", {"n": n}) for n in range(5)]

    assert results == [{"n": n} for n in range(5)]


def test_server_notifications_are_skipped_and_its_requests_answered() -> None:
    """A server may send notifications (logs, progress) and requests (ping)
    before the response we wait for. Unanswered requests would leave it waiting."""
    with McpServer.start(fake()) as server:
        answers = server.request("test/chatty")["answers"]

    ping, sampling = answers
    assert ping == {"jsonrpc": "2.0", "id": "s1", "result": {}}
    assert sampling["id"] == "s2"
    assert sampling["error"]["code"] == -32601  # we support no other server requests


# --- failures: always McpError, never a hang ----------------------------------------


@pytest.mark.parametrize(
    ("method", "code"),
    [("test/error", -32000), ("no/such/method", -32601)],
)
def test_an_error_response_raises_mcp_error_with_its_code(method: str, code: int) -> None:
    with McpServer.start(fake()) as server, pytest.raises(McpError) as raised:
        server.request(method)

    assert raised.value.code == code


def test_a_server_that_does_not_reply_in_time_raises_mcp_error() -> None:
    with McpServer.start(fake(), timeout=0.3) as server:
        start = time.monotonic()
        with pytest.raises(McpError):
            server.request("test/sleep", {"seconds": 2})

        assert time.monotonic() - start < 1.5


def test_a_server_that_keeps_talking_without_replying_still_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deadline holds even while lines keep arriving: here, endless notifications."""
    monkeypatch.setattr(mcp, "CLOSE_GRACE", 0.2)  # it never reads its closed input: killed
    with McpServer.start(fake(), timeout=0.3) as server:
        start = time.monotonic()
        with pytest.raises(McpError):
            server.request("test/flood")

        assert time.monotonic() - start < 1.5


def test_a_late_reply_is_not_mistaken_for_the_next_response() -> None:
    """The reply to the request we gave up on arrives first: it must be dropped."""
    # Give up on the sleep at 0.5 s; its reply comes at 0.6 s, so the echo after it
    # waits ~0.1 s: well inside its own 0.5 s (equal times made this test flaky).
    with McpServer.start(fake(), timeout=0.5) as server:
        with pytest.raises(McpError):
            server.request("test/sleep", {"seconds": 0.6})
        next_result = server.request("test/echo", {"n": 1})

    assert next_result == {"n": 1}


def test_a_server_that_exits_mid_request_raises_mcp_error_at_once_every_time() -> None:
    """Noticed when its output closes, not after waiting out the timeout."""
    with McpServer.start(fake(), timeout=10) as server:
        start = time.monotonic()
        with pytest.raises(McpError):
            server.request("test/exit")
        with pytest.raises(McpError):
            server.request("test/echo", {})  # still an McpError, not a hang or a crash

        assert time.monotonic() - start < 2


def test_a_line_that_is_not_json_raises_mcp_error() -> None:
    with McpServer.start(fake()) as server, pytest.raises(McpError):
        server.request("test/garbage")


def test_a_closed_server_raises_mcp_error() -> None:
    server = McpServer.start(fake())
    server.close()

    with pytest.raises(McpError):
        server.request("test/echo", {})


# --- ending the server --------------------------------------------------------------


def test_closing_ends_the_server_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    with McpServer.start(fake("--pid-file", str(pid_file))):
        assert is_running(pid_file)

    assert not is_running(pid_file)


def test_a_server_that_ignores_its_closed_input_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp, "CLOSE_GRACE", 0.2)
    pid_file = tmp_path / "pid"
    server = McpServer.start(fake("--ignore-eof", "--pid-file", str(pid_file)))

    start = time.monotonic()
    server.close()
    server.close()  # closing twice is harmless

    assert not is_running(pid_file)
    assert time.monotonic() - start < 5


# --- a real server (opt-in: downloads and runs mcp-server-time with uvx) -----------


@pytest.mark.skipif(os.environ.get("MCP_LIVE") != "1", reason="set MCP_LIVE=1 to run")
def test_a_real_server_completes_the_handshake_and_lists_its_tools() -> None:
    with McpServer.start(["uvx", "mcp-server-time"], timeout=120) as server:
        tools = server.request("tools/list")["tools"]

    assert server.info["name"] == "mcp-time"
    assert "get_current_time" in [tool["name"] for tool in tools]
