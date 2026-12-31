"""The Desk as it runs when deployed: health check, public hostname and shutdown.

These run the real `desk` command in its own process, configured the way the
container is, because signals and environment variables belong to a process.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from ops_desk.desk.__main__ import SHUTDOWN_TIMEOUT_SECONDS
from ops_desk.tracing import FLUSH_TIMEOUT_SECONDS

PUBLIC_HOST = "desk.example"
STARTUP_TIMEOUT_SECONDS = 20


@contextmanager
def desk_process(*python_args: str, **env: str) -> Generator[tuple[str, subprocess.Popen[bytes]]]:
    """Run `desk` on 0.0.0.0 with `env` set; yield its base URL and process.

    Auth is off, on purpose; tests/test_desk_auth.py covers a Desk with auth on.
    `python_args` replace `-m ops_desk.desk`, to start it another way.
    """
    entry = python_args or ("-m", "ops_desk.desk")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, *entry, "--host", "0.0.0.0", "--port", str(port)],
        env={**os.environ, "DESK_AUTH": "off", **env},
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while _status(f"{url}/health") is None:
            assert process.poll() is None, "the Desk exited before it was ready"
            assert time.monotonic() < deadline, "the Desk never answered"
            time.sleep(0.05)
        yield url, process
    finally:
        process.kill()
        process.wait()


def _status(url: str, *, host: str | None = None, body: bytes | None = None) -> int | None:
    """The response's status, or None if nothing is listening yet."""
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if host is not None:
        headers["Host"] = host
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, data=body, headers=headers), timeout=5
        ) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except urllib.error.URLError:
        return None


def _call_mcp(url: str, host: str) -> int | None:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
    return _status(f"{url}/mcp", host=host, body=body)


def test_only_a_configured_hostname_can_reach_the_tools() -> None:
    with desk_process(DESK_ALLOWED_HOSTS=PUBLIC_HOST) as (url, _):
        assert _call_mcp(url, PUBLIC_HOST) == 200
        # Local use keeps working, on any port.
        assert _call_mcp(url, "localhost:8000") == 200
        # The DNS-rebinding protection is still on for every other name.
        assert _call_mcp(url, "attacker.example") == 421
        assert _call_mcp(url, f"{PUBLIC_HOST}.attacker.example") == 421


def test_no_public_hostname_is_accepted_by_default() -> None:
    # Listening on every address doesn't by itself open the Desk to any name.
    with desk_process(DESK_ALLOWED_HOSTS="") as (url, _):
        assert _call_mcp(url, PUBLIC_HOST) == 421


def test_the_health_check_answers_whatever_the_host_header() -> None:
    # Fly calls it on the machine's private address, not the public hostname.
    with desk_process() as (url, _):
        with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
            assert json.load(response) == {"status": "ok"}
        assert _status(f"{url}/health", host="172.19.0.2:8000") == 200


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_sigterm_shuts_the_desk_down_cleanly(capfd: pytest.CaptureFixture[str]) -> None:
    # Fly sends it each time the machine scales to zero.
    with desk_process() as (_, process):
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=5)
    assert "Application shutdown complete" in capfd.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_stuck_request_cannot_hold_up_shutdown() -> None:
    # The real command, with the timeout cut to 1 s to keep the test quick.
    short_timeout = (
        "from ops_desk.desk import __main__ as desk; desk.SHUTDOWN_TIMEOUT_SECONDS = 1; desk.main()"
    )
    with desk_process("-c", short_timeout) as (url, process):
        port = int(url.rsplit(":", 1)[1])
        with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
            # Promise a body and never send it. The server answers "100
            # Continue" when the Desk starts waiting for that body, so the
            # request is known to be in progress when the signal arrives.
            client.sendall(
                b"POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                b"Content-Length: 10\r\nExpect: 100-continue\r\n\r\n"
            )
            assert client.recv(1024).startswith(b"HTTP/1.1 100")
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=10)


def test_the_desk_shuts_down_before_fly_kills_it() -> None:
    fly = tomllib.loads((Path(__file__).parents[1] / "fly.toml").read_text())
    assert fly["kill_signal"] == "SIGTERM"
    assert fly["kill_timeout"] > SHUTDOWN_TIMEOUT_SECONDS + FLUSH_TIMEOUT_SECONDS
