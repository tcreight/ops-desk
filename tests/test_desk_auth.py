"""The Desk as an OAuth resource server: who gets a 401, who gets a 403, who gets in."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from mcp import Client
from mcp.client.oauth import BearerAuth
from mcp.server.mcpserver import MCPServer

from ops_desk.desk import access_tokens
from ops_desk.desk import app as desk_app
from ops_desk.desk.access_tokens import (
    FETCH_AT_MOST_EVERY_SECONDS,
    KEYS_LAST_SECONDS,
    LEEWAY_SECONDS,
    AuthKitTokenVerifier,
    RefusedError,
    SigningKeys,
)
from ops_desk.desk.auth import AuthSettings
from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from tests.fake_issuer import FakeIssuer, running_issuer
from tests.helpers import running_desk_with_auth

pytestmark = pytest.mark.anyio

# One valid call to each tool. `test_every_tool_is_covered` keeps it complete.
CALLS: dict[str, dict[str, Any]] = {
    "list_hosts": {},
    "get_host": {"name": "pve-1"},
    "list_containers": {},
    "get_container": {"name": "media"},
    "get_gpu_status": {"host": "gpu-1"},
    "get_metric_series": {"subject": "pve-3", "metric": "disk_io_latency_ms"},
    "search_logs": {"subject": "pve-3"},
    "get_incident": {},
}


def failing_disk() -> SimulatedLab:
    return SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))


@pytest.fixture
async def desk() -> AsyncIterator[tuple[str, FakeIssuer]]:
    async with running_desk_with_auth(failing_disk()) as running:
        yield running


async def post(
    url: str, token: str | None, method: str = "tools/list", **params: Any
) -> httpx2.Response:
    """One MCP message as plain HTTP. An MCP client would hide the status code."""
    headers = {"Accept": "application/json, text/event-stream"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx2.AsyncClient(timeout=20) as client:
        return await client.post(
            url,
            headers=headers,
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        )


# --- No token: 401, and where to get one -------------------------------------------


async def test_without_a_token_the_answer_is_401_and_points_to_the_metadata(
    desk: tuple[str, FakeIssuer],
) -> None:
    url, issuer = desk
    response = await post(url, None)
    assert response.status_code == 401
    metadata_url = url.replace("/mcp", "/.well-known/oauth-protected-resource/mcp")
    challenge = response.headers["WWW-Authenticate"]
    assert challenge.startswith("Bearer ")
    assert f'resource_metadata="{metadata_url}"' in challenge
    assert 'scope="lab:read"' in challenge
    # RFC 6750: no error code for a caller who sent no token.
    assert "error=" not in challenge

    async with httpx2.AsyncClient() as client:
        metadata = (await client.get(metadata_url)).json()
    assert metadata["resource"] == url
    assert metadata["authorization_servers"] == [issuer.url]
    assert metadata["scopes_supported"] == ["lab:read"]
    assert metadata["bearer_methods_supported"] == ["header"]


async def test_the_metadata_shows_the_public_https_url_whatever_the_request_says() -> None:
    # Fly's proxy ends HTTPS, so the Desk itself only ever sees plain HTTP.
    auth = AuthSettings("https://auth.example", "https://desk.example", frozenset({"user_1"}))
    app = desk_app.create_app(failing_disk(), allowed_hosts=["desk.example"], auth=auth)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://10.0.0.2:8000") as client:
        response = await client.post("/mcp", headers={"Host": "desk.example"}, json={})
        assert response.status_code == 401
        path = "/.well-known/oauth-protected-resource/mcp"
        challenge = response.headers["WWW-Authenticate"]
        assert f'resource_metadata="https://desk.example{path}"' in challenge
        metadata = (await client.get(path)).json()
    assert metadata["resource"] == "https://desk.example/mcp"
    # Exactly as configured: clients compare issuers character by character.
    assert metadata["authorization_servers"] == ["https://auth.example"]


async def test_the_health_check_needs_no_token(desk: tuple[str, FakeIssuer]) -> None:
    url, _ = desk
    async with httpx2.AsyncClient() as client:
        response = await client.get(url.replace("/mcp", "/health"))
    assert response.json() == {"status": "ok"}


# --- Scopes: 403 -------------------------------------------------------------------


async def test_every_tool_is_covered(desk: tuple[str, FakeIssuer]) -> None:
    url, issuer = desk
    async with Client(url, auth=BearerAuth(issuer.token())) as client:
        listed = await client.list_tools()
    assert {tool.name for tool in listed.tools} == set(CALLS)
    assert len(CALLS) == 8


@pytest.mark.parametrize("tool", CALLS)
async def test_each_tool_needs_lab_read(tool: str, desk: tuple[str, FakeIssuer]) -> None:
    url, issuer = desk
    call = {"name": tool, "arguments": CALLS[tool]}

    # A token for something else, and one with no scope at all.
    for scope in ("investigations:write openid", None):
        refused = await post(url, issuer.token(scope=scope), "tools/call", **call)
        assert refused.status_code == 403
        challenge = refused.headers["WWW-Authenticate"]
        assert 'error="insufficient_scope"' in challenge
        assert 'scope="lab:read"' in challenge
        assert "resource_metadata=" in challenge

    allowed = await post(url, issuer.token(scope="openid lab:read"), "tools/call", **call)
    assert allowed.status_code == 200
    assert allowed.json()["result"]["isError"] is False


@pytest.mark.parametrize("scope", ["lab:reader", "lab", "LAB:READ", "lab:read,openid"])
async def test_a_scope_that_only_looks_similar_is_not_enough(
    scope: str, desk: tuple[str, FakeIssuer]
) -> None:
    url, issuer = desk
    assert (await post(url, issuer.token(scope=scope))).status_code == 403


async def test_a_new_tool_needs_lab_read_without_anyone_saying_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build = desk_app.build_mcp_server

    def build_with_one_more(*args: Any, **options: Any) -> MCPServer:
        server = build(*args, **options)

        @server.tool()
        def added_later() -> str:  # pyright: ignore[reportUnusedFunction]
            return "reached"

        return server

    monkeypatch.setattr(desk_app, "build_mcp_server", build_with_one_more)
    async with running_desk_with_auth(failing_disk()) as (url, issuer):
        call: dict[str, Any] = {"name": "added_later", "arguments": {}}
        refused = await post(url, issuer.token(scope="openid"), "tools/call", **call)
        assert refused.status_code == 403
        allowed = await post(url, issuer.token(), "tools/call", **call)
        assert "reached" in allowed.text


# --- Tokens that aren't valid here: 401 -----------------------------------------------


def _hmac_with_the_public_key(issuer: FakeIssuer) -> str:
    """The classic confusion: an HMAC whose key is the public key everyone can read."""
    public_key = issuer.private_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )

    def encoded(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).decode().rstrip("=")

    # By hand, because PyJWT refuses to sign with such a key.
    header = {"alg": "HS256", "kid": issuer.key_id}
    signed = (
        f"{encoded(json.dumps(header).encode())}.{encoded(json.dumps(issuer.claims()).encode())}"
    )
    return f"{signed}.{encoded(hmac.digest(public_key, signed.encode(), hashlib.sha256))}"


def _tampered(issuer: FakeIssuer) -> str:
    header, _, signature = issuer.token(scope="openid").split(".")
    _, payload, _ = issuer.token(scope="lab:read").split(".")
    return f"{header}.{payload}.{signature}"


def _new_rsa_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _from_now(seconds: float) -> int:
    return int(time.time() + seconds)


BAD_TOKENS: dict[str, Callable[[FakeIssuer], str]] = {
    "wrong issuer": lambda i: i.token(iss="https://other.example"),
    "issuer with a slash": lambda i: i.token(iss=f"{i.url}/"),
    "wrong audience": lambda i: i.token(aud="https://other.example/mcp"),
    # What AuthKit puts in ID tokens, M2M tokens and logins without a resource.
    "a client id as audience": lambda i: i.token(aud="client_123"),
    "no audience": lambda i: i.token(aud=None),
    "expired": lambda i: i.token(exp=_from_now(-LEEWAY_SECONDS - 5)),
    "no expiry": lambda i: i.token(exp=None),
    "not valid yet": lambda i: i.token(nbf=_from_now(LEEWAY_SECONDS + 60)),
    "issued in the future": lambda i: i.token(iat=_from_now(LEEWAY_SECONDS + 60)),
    "no user": lambda i: i.token(sub=None),
    "no client": lambda i: i.token(client_id=None),
    "a client that is not a string": lambda i: i.token(client_id=123),
    "an AuthKit agent": lambda i: i.token(sub_profile="ai_agent"),
    "alg none": lambda i: jwt.encode(i.claims(), "", algorithm="none", headers={"kid": i.key_id}),
    "HMAC with the public key": _hmac_with_the_public_key,
    "another RSA algorithm": lambda i: i.sign(i.claims(), algorithm="RS512"),
    "an elliptic curve key": lambda i: i.sign(
        i.claims(), key=ec.generate_private_key(ec.SECP256R1()), algorithm="ES256"
    ),
    "somebody else's key": lambda i: i.sign(i.claims(), key=_new_rsa_key()),
    "no key id": lambda i: jwt.encode(i.claims(), i.private_key, algorithm="RS256"),
    "a changed payload": _tampered,
    "not a token": lambda _: "junk",
    "a header nested too deep": lambda _: (
        base64.urlsafe_b64encode(b"[" * 20_000).decode().rstrip("=") + ".e30.x"
    ),
}


@pytest.mark.parametrize("kind", BAD_TOKENS)
async def test_a_token_that_is_not_valid_here_gets_401(
    kind: str, desk: tuple[str, FakeIssuer], caplog: pytest.LogCaptureFixture
) -> None:
    url, issuer = desk
    token = BAD_TOKENS[kind](issuer)
    response = await post(url, token)
    assert response.status_code == 401
    assert 'error="invalid_token"' in response.headers["WWW-Authenticate"]
    assert "resource_metadata=" in response.headers["WWW-Authenticate"]
    assert token not in caplog.text


@pytest.mark.parametrize(
    "changes",
    [
        {"exp": -LEEWAY_SECONDS + 10},
        {"nbf": LEEWAY_SECONDS - 10},
        {"iat": LEEWAY_SECONDS - 10},
    ],
)
async def test_clocks_may_disagree_a_little(
    changes: dict[str, int], desk: tuple[str, FakeIssuer]
) -> None:
    url, issuer = desk
    token = issuer.token(**{name: _from_now(seconds) for name, seconds in changes.items()})
    assert (await post(url, token)).status_code == 200


async def test_a_token_without_the_newer_typ_header_is_accepted(
    desk: tuple[str, FakeIssuer],
) -> None:
    # AuthKit leaves `typ: at+jwt` out for older teams.
    url, issuer = desk
    assert (await post(url, issuer.sign(issuer.claims(), typ="JWT"))).status_code == 200


# --- The allowlist -----------------------------------------------------------------


async def test_an_account_that_is_not_allowlisted_is_refused(
    desk: tuple[str, FakeIssuer],
) -> None:
    # A perfectly good token, as if AuthKit's sign-up had been left open.
    url, issuer = desk
    response = await post(url, issuer.token(sub="user_stranger"))
    # Not a 401 or a missing scope: logging in again would change nothing.
    assert response.status_code == 403
    assert "WWW-Authenticate" not in response.headers
    # A JSON-RPC error, so that an MCP client can tell its user why.
    assert response.json()["error"]["message"] == "user_stranger is not on this Desk's allowlist."


# --- Signing keys ------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_a_rotated_key_works_at_once_and_the_old_one_stops() -> None:
    async with running_issuer("https://desk.example/mcp") as issuer:
        clock = Clock()
        keys = SigningKeys(f"{issuer.url}/oauth2/jwks", clock)
        old = issuer.key_id
        assert await keys.get(old)
        issuer.rotate_key()
        clock.now += FETCH_AT_MOST_EVERY_SECONDS
        assert await keys.get(issuer.key_id)
        assert await keys.get(old) is None


async def test_unknown_key_ids_cannot_make_the_desk_hammer_authkit() -> None:
    async with running_issuer("https://desk.example/mcp") as issuer:
        keys = SigningKeys(f"{issuer.url}/oauth2/jwks", Clock())
        assert await keys.get(issuer.key_id)
        for number in range(50):
            assert await keys.get(f"made-up-{number}") is None
        assert issuer.jwks_fetches == 1


async def test_failed_fetches_are_limited_too_and_let_nobody_in() -> None:
    async with running_issuer("https://desk.example/mcp") as issuer:
        clock = Clock()
        keys = SigningKeys(f"{issuer.url}/oauth2/jwks", clock)
        issuer.jwks_status = 500
        for _ in range(20):
            with pytest.raises(RefusedError):
                await keys.get(issuer.key_id)
        assert issuer.jwks_fetches == 1
        issuer.jwks_status = 200
        clock.now += FETCH_AT_MOST_EVERY_SECONDS
        assert await keys.get(issuer.key_id)


async def test_a_key_newer_than_the_last_fetch_is_a_503_until_the_next_one(
    desk: tuple[str, FakeIssuer],
) -> None:
    # A 401 would send the client off to log in again, for a token that is fine.
    url, issuer = desk
    assert (await post(url, issuer.token())).status_code == 200
    issuer.rotate_key()
    long_ago = _from_now(-LEEWAY_SECONDS - 60)
    for _ in range(5):
        assert (await post(url, issuer.token())).status_code == 503
        # The Desk has looked since this one was signed, so its key isn't AuthKit's.
        assert (await post(url, issuer.token(iat=long_ago))).status_code == 401
        assert (await post(url, issuer.token(iat="now"))).status_code == 401
    assert issuer.jwks_fetches == 1


async def test_keys_that_trickle_in_do_not_hold_callers_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(access_tokens, "FETCH_TIMEOUT_SECONDS", 0.5)
    async with running_issuer("https://desk.example/mcp") as issuer:
        issuer.jwks_takes_seconds = 4
        keys = SigningKeys(f"{issuer.url}/oauth2/jwks")
        started_at = time.monotonic()
        with pytest.raises(RefusedError):
            await keys.get(issuer.key_id)
        assert time.monotonic() - started_at < 2


async def test_keys_outlive_a_short_outage_but_not_a_long_one() -> None:
    async with running_issuer("https://desk.example/mcp") as issuer:
        clock = Clock()
        keys = SigningKeys(f"{issuer.url}/oauth2/jwks", clock)
        assert await keys.get(issuer.key_id)
        issuer.jwks_status = 500
        clock.now += KEYS_LAST_SECONDS - 1
        assert await keys.get(issuer.key_id)
        clock.now += 1
        with pytest.raises(RefusedError):
            await keys.get(issuer.key_id)


async def test_an_unreachable_authkit_is_a_503_not_a_bad_token(
    desk: tuple[str, FakeIssuer],
) -> None:
    # A 401 would send every client off to log in again, for nothing.
    url, issuer = desk
    issuer.jwks_status = 500
    response = await post(url, issuer.token())
    assert response.status_code == 503
    assert "can't check tokens at the moment" in response.text
    assert response.headers["Retry-After"] == str(FETCH_AT_MOST_EVERY_SECONDS)
    # Without a token there is nothing to check, so that answer doesn't change.
    assert (await post(url, None)).status_code == 401


# --- Nothing is kept ------------------------------------------------------------------


async def test_the_desk_keeps_no_token() -> None:
    async with running_issuer("https://desk.example/mcp") as issuer:
        settings = AuthSettings(issuer.url, "https://desk.example", frozenset({"user_allowed"}))
        verifier = AuthKitTokenVerifier(settings, issuer.resource, SigningKeys(settings.jwks_url))
        token = issuer.token()
        granted = await verifier.verify_token(token)
        assert granted is not None
        assert granted.scopes == ["lab:read"]
        assert granted.subject == "user_allowed"
        # The request's own object doesn't hold it, nor does anything that
        # outlives the request.
        assert token not in repr(granted)
        keys: SigningKeys = vars(verifier)["_keys"]
        assert token not in f"{vars(verifier)} {vars(keys)}"
