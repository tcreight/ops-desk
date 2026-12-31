"""Prove a running Desk works from outside, as a real MCP client would use it.

    uv run python -m tools.desk_smoke <base URL> --scenario <name> --auth required|off

Waits for the health check, then opens the public replay pages, which need no token
either way. With auth off, it then calls `list_hosts` over MCP
and compares the answer with the hosts of the packaged Scenario the Desk should
be serving.

With auth required, it checks that the Desk turns away a caller without a valid
token, that it can fetch its issuer's signing keys, and that a client could find
its way from that refusal to the issuer's login. It calls `list_hosts` too if
ONCALL_DESK_TOKEN holds an access token. AuthKit's last five minutes and need a
person to log in, so the check after a deploy has none; the `image` job, with an
issuer of its own, does.

CI runs it against the built image, and against Fly after each deploy.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import sys
import time
import urllib.request

import httpx2
from mcp import Client
from mcp.client.oauth import BearerAuth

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


async def check_list_hosts(base_url: str, scenario: str, token: str | None = None) -> None:
    """Call `list_hosts` and compare it with the packaged `scenario`'s hosts."""
    lab = SimulatedLab(load_scenario(packaged_scenarios()[scenario]))
    expected = {"result": [host.model_dump(mode="json") for host in lab.list_hosts()]}
    async with Client(f"{base_url}/mcp", auth=BearerAuth(token) if token else None) as client:
        result = await client.call_tool("list_hosts", {})
    if result.is_error or result.structured_content != expected:
        raise SystemExit(f"list_hosts did not return the {scenario} Scenario's hosts: {result}")


def check_replay(base_url: str) -> None:
    """Fail unless anybody can open the replay pages, or is told there is no database."""
    # Longer than the Desk gives itself, so that its own answer arrives.
    response = httpx2.get(f"{base_url}/replay", timeout=30)
    if response.status_code not in (200, 501):
        raise SystemExit(f"{base_url}/replay answered {response.status_code}")
    if "<h1>" not in response.text or "Content-Security-Policy" not in response.headers:
        raise SystemExit(f"{base_url}/replay is not the replay page")
    shows = "shows Investigations" if response.status_code == 200 else "has no database"
    sys.stdout.write(f"{base_url}/replay: open to everyone, and {shows}\n")


def _expect(what: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise SystemExit(f"{what} is {actual!r}, not {expected!r}")


def _forged_token() -> str:
    """Looks like one of the issuer's, so the Desk has to fetch the keys to refuse it."""
    header, payload = b'{"alg":"RS256","kid":"desk-smoke"}', b"{}"
    parts = (base64.urlsafe_b64encode(part).decode().rstrip("=") for part in (header, payload))
    return ".".join([*parts, "forgedforged"])


def check_auth(base_url: str) -> None:
    """Fail unless the Desk refuses strangers and points them to a working issuer."""
    with httpx2.Client(timeout=30) as client:
        refused = client.post(f"{base_url}/mcp", json={})
        _expect("the status without a token", refused.status_code, 401)
        metadata_url = f"{base_url}/.well-known/oauth-protected-resource/mcp"
        challenge = refused.headers.get("WWW-Authenticate", "")
        if f'resource_metadata="{metadata_url}"' not in challenge:
            raise SystemExit(f"the 401 doesn't point to {metadata_url}: {challenge!r}")
        forged = {"Authorization": f"Bearer {_forged_token()}"}
        # A 503 here means the Desk can't fetch the issuer's signing keys.
        status = client.post(f"{base_url}/mcp", json={}, headers=forged).status_code
        _expect("the status with a forged token", status, 401)

        metadata = client.get(metadata_url).raise_for_status().json()
        _expect("the metadata's resource", metadata["resource"], f"{base_url}/mcp")
        (issuer,) = metadata["authorization_servers"]
        found = client.get(f"{issuer}/.well-known/oauth-authorization-server")
        server = found.raise_for_status().json()
        _expect("the issuer's own name for itself", server["issuer"], issuer)
        # Where the Desk looks for them, without asking.
        _expect("the issuer's jwks_uri", server["jwks_uri"], f"{issuer}/oauth2/jwks")
        if "registration_endpoint" not in server:
            raise SystemExit(f"{issuer} has Dynamic Client Registration turned off")


def main() -> None:
    parser = argparse.ArgumentParser(prog="desk_smoke", description="Smoke-test a running Desk.")
    parser.add_argument("url", help="base URL of the Desk, without /mcp")
    parser.add_argument(
        "--scenario",
        choices=packaged_scenarios(),
        default="base",
        help="packaged Scenario it should serve",
    )
    parser.add_argument(
        "--auth",
        choices=("required", "off"),
        required=True,
        help="whether the Desk should ask for a token; the check fails if it does otherwise",
    )
    parser.add_argument("--timeout", type=float, default=60, help="seconds to wait for health")
    args = parser.parse_args()
    base_url = str(args.url).rstrip("/")
    wait_for_health(base_url, float(args.timeout))
    check_replay(base_url)
    token = os.environ.get("ONCALL_DESK_TOKEN") or None
    if args.auth == "required":
        check_auth(base_url)
        sys.stdout.write(f"{base_url}: refuses callers without a valid token\n")
        if token is None:
            sys.stdout.write("list_hosts was not called: there is no ONCALL_DESK_TOKEN\n")
            return
    else:
        token = None
    asyncio.run(check_list_hosts(base_url, str(args.scenario), token))
    sys.stdout.write(f"{base_url}: healthy, and list_hosts matches {args.scenario}\n")


if __name__ == "__main__":
    main()
