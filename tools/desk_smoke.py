"""Prove a running Desk works from outside, as a real MCP client would use it.

    uv run python -m tools.desk_smoke <base URL> --scenario <name>

Waits for the health check, then calls `list_hosts` over MCP and compares the
answer with the hosts of the packaged Scenario the Desk should be serving. CI
runs it against the built image, and against Fly after each deploy.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import urllib.request

from mcp import Client

from ops_desk.lab.scenario import load_scenario, packaged_scenarios
from ops_desk.lab.simulated import SimulatedLab


def wait_for_health(base_url: str, timeout_seconds: float) -> None:
    """Return once /health answers 200. Fails with the last error at the timeout."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=10):
                return
        # OSError covers a refused or reset connection as well as an HTTP error.
        except OSError as error:
            if time.monotonic() >= deadline:
                raise SystemExit(f"{base_url}/health is not healthy: {error}") from error
        time.sleep(0.5)


async def check_list_hosts(base_url: str, scenario: str) -> None:
    """Call `list_hosts` and compare it with the packaged `scenario`'s hosts."""
    lab = SimulatedLab(load_scenario(packaged_scenarios()[scenario]))
    expected = {"result": [host.model_dump(mode="json") for host in lab.list_hosts()]}
    async with Client(f"{base_url}/mcp") as client:
        result = await client.call_tool("list_hosts", {})
    if result.is_error or result.structured_content != expected:
        raise SystemExit(f"list_hosts did not return the {scenario} Scenario's hosts: {result}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="desk_smoke", description="Smoke-test a running Desk.")
    parser.add_argument("url", help="base URL of the Desk, without /mcp")
    parser.add_argument(
        "--scenario",
        choices=packaged_scenarios(),
        default="base",
        help="packaged Scenario it should serve",
    )
    parser.add_argument("--timeout", type=float, default=60, help="seconds to wait for health")
    args = parser.parse_args()
    base_url = str(args.url).rstrip("/")
    wait_for_health(base_url, float(args.timeout))
    asyncio.run(check_list_hosts(base_url, str(args.scenario)))
    sys.stdout.write(f"{base_url}: healthy, and list_hosts matches {args.scenario}\n")


if __name__ == "__main__":
    main()
