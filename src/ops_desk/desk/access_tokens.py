"""Check the access tokens that WorkOS AuthKit issues for this Desk.

The MCP SDK reads the Authorization header, answers 401 and 403 and publishes
the protected-resource metadata. What it leaves to us is here: whether a token
is genuine, meant for this Desk, and held by somebody on the allowlist.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, cast

import anyio
import httpx2
import jwt
from mcp.server.auth.provider import AccessToken
from mcp.types import INVALID_REQUEST
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ops_desk.desk.auth import AuthSettings
from ops_desk.desk.request_log import note_refusal
from ops_desk.logs import get_logger

_log = get_logger(__name__)

# The one algorithm AuthKit signs with. The token's own header never gets to
# choose, which rules out `none` and an HMAC keyed with the public key.
ALGORITHM = "RS256"
# For clocks that disagree a little. AuthKit's tokens last five minutes.
LEEWAY_SECONDS = 30
# How long the signing keys are used before they are fetched again. A key that
# AuthKit withdraws stops working here within this time.
KEYS_LAST_SECONDS = 600
# At most one fetch in this time, whatever callers send. A new key is still
# picked up on first use, unless keys were fetched this recently.
FETCH_AT_MOST_EVERY_SECONDS = 30
# For the whole fetch. The HTTP client's own timeout starts again with every read,
# so a slow trickle would never reach it.
FETCH_TIMEOUT_SECONDS = 5


class RefusedError(Exception):
    """A refusal that a 401 would misreport, because logging in again can't help."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class SigningKeys:
    """AuthKit's public keys, fetched when needed and kept in memory."""

    def __init__(self, url: str, clock: Callable[[], float] = time.monotonic) -> None:
        self._url = url
        self._clock = clock
        self._keys: Mapping[str, jwt.PyJWK] = {}
        self._expire_at = float("-inf")
        self._next_fetch_at = float("-inf")
        # By the wall clock, to compare with a token's `iat`.
        self._fetched_at = float("-inf")
        self._last_fetch_failed = False
        self._lock = anyio.Lock()

    async def get(self, key_id: str, issued_at: object = None) -> jwt.PyJWK | None:
        """Return the key, or None if AuthKit has no such key.

        `issued_at` is the token's own claim of when it was signed. It isn't
        verified, and only chooses between two ways to refuse.

        Raises `RefusedError` if the keys can't be fetched, so that nobody gets
        in on keys that are out of date. Also if the key may be newer than the
        last fetch and it's too soon for another: a 401 would send the client
        off to log in again, for a token that works half a minute later.
        """
        if key := self._current(key_id):
            return key
        async with self._lock:
            # Another request may have fetched them while this one waited.
            if key := self._current(key_id):
                return key
            if self._clock() >= self._next_fetch_at:
                self._next_fetch_at = self._clock() + FETCH_AT_MOST_EVERY_SECONDS
                await self._fetch()
                may_be_newer = False
            else:
                may_be_newer = (
                    isinstance(issued_at, int | float)
                    and issued_at > self._fetched_at - LEEWAY_SECONDS
                )
            key = self._current(key_id)
            if (
                self._last_fetch_failed
                or self._clock() >= self._expire_at
                or (key is None and may_be_newer)
            ):
                raise RefusedError(
                    503, "The Desk can't check tokens at the moment. Try again shortly."
                )
            return key

    def _current(self, key_id: str) -> jwt.PyJWK | None:
        return self._keys.get(key_id) if self._clock() < self._expire_at else None

    async def _fetch(self) -> None:
        # Stands unless the fetch finishes, even if the caller goes away.
        self._last_fetch_failed = True
        started_at = time.time()
        try:
            with anyio.fail_after(FETCH_TIMEOUT_SECONDS):
                async with httpx2.AsyncClient(timeout=FETCH_TIMEOUT_SECONDS) as client:
                    response = await client.get(self._url)
                    response.raise_for_status()
            keys = _usable_keys(response.json())
        except (httpx2.HTTPError, TimeoutError, ValueError, RecursionError) as error:
            _log.warning(
                "signing keys not fetched", error_type=type(error).__name__, exc_info=error
            )
            return
        self._keys = keys
        self._fetched_at = started_at
        self._expire_at = self._clock() + KEYS_LAST_SECONDS
        self._last_fetch_failed = False


def _usable_keys(document: Any) -> dict[str, jwt.PyJWK]:
    """The RSA signing keys in a JWKS, by id. Any other kind is ignored."""
    listed: Any = cast(dict[str, Any], document).get("keys") if isinstance(document, dict) else None
    keys: dict[str, jwt.PyJWK] = {}
    for item in cast(list[Any], listed) if isinstance(listed, list) else []:
        if not isinstance(item, dict):
            continue
        fields = cast(dict[str, Any], item)
        key_id = fields.get("kid")
        if (
            isinstance(key_id, str)
            and fields.get("kty") == "RSA"
            and fields.get("use", "sig") == "sig"
            and fields.get("alg", ALGORITHM) == ALGORITHM
        ):
            try:
                keys[key_id] = jwt.PyJWK(fields, algorithm=ALGORITHM)
            except jwt.PyJWTError:
                _log.warning("unreadable signing key ignored")
    if not keys:
        raise ValueError("no usable signing keys")
    return keys


class AuthKitTokenVerifier:
    """The SDK's `TokenVerifier`, for AuthKit tokens issued for `resource`."""

    def __init__(self, settings: AuthSettings, resource: str, keys: SigningKeys) -> None:
        self._settings = settings
        self._resource = resource
        self._keys = keys

    async def verify_token(self, token: str) -> AccessToken | None:
        """Return what the token grants, or None if it isn't valid here.

        Raises `RefusedError` for a valid token whose user isn't allowed in.
        """
        try:
            claims = await self._claims(token)
        # ValueError and RecursionError: JSON made to break the parser.
        except (jwt.PyJWTError, ValueError, RecursionError) as error:
            # Logs the error's name only. Its message can quote the token's claims.
            note_refusal("invalid token", error)
            return None
        user = str(claims["sub"])
        if user not in self._settings.allowed_users:
            # The caller proved this id is theirs, and needs it to ask for access.
            raise RefusedError(403, f"{user} is not on this Desk's allowlist.")
        scope = claims.get("scope")
        return AccessToken(
            # Left out: nothing here needs it again, and this object could be
            # printed or logged.
            token="",
            client_id=claims["client_id"],
            scopes=scope.split() if isinstance(scope, str) else [],
            # The SDK checks this again, with no leeway of its own.
            expires_at=int(claims["exp"]) + LEEWAY_SECONDS,
            resource=self._resource,
            subject=user,
            claims={"iss": claims["iss"]},
        )

    async def _claims(self, token: str) -> dict[str, Any]:
        header = jwt.get_unverified_header(token)
        key_id = header.get("kid")
        # Before looking for the key, so that junk never causes a fetch.
        if header.get("alg") != ALGORITHM or not isinstance(key_id, str):
            raise jwt.InvalidTokenError("not signed the way AuthKit signs")
        unverified: dict[str, Any] = jwt.decode(token, options={"verify_signature": False})
        key = await self._keys.get(key_id, unverified.get("iat"))
        if key is None:
            raise jwt.InvalidTokenError("signed with an unknown key")
        claims: dict[str, Any] = jwt.decode(
            token,
            key.key,
            algorithms=[ALGORITHM],
            issuer=self._settings.issuer,
            audience=self._resource,
            leeway=LEEWAY_SECONDS,
            options={"require": ["iss", "aud", "sub", "client_id", "exp", "iat"]},
        )
        # AuthKit signs tokens for AI agents of its own with the same keys, and
        # its docs say to refuse them unless you mean to accept them.
        if claims.get("sub_profile") == "ai_agent":
            raise jwt.InvalidTokenError("an AuthKit agent token")
        if not isinstance(claims["client_id"], str):
            raise jwt.InvalidTokenError("client_id is not a string")
        return claims


class AnswerRefusals:
    """ASGI middleware that turns a `RefusedError` into its HTTP response.

    The SDK's `TokenVerifier` can only say "invalid token", which is a 401 and
    sends the client off to log in again.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self._app(scope, receive, send)
        except RefusedError as refused:
            note_refusal(
                "user not allowed" if refused.status == 403 else "signing keys not available"
            )
            # Raised while reading the headers, so nothing has been sent yet. An
            # MCP client shows a JSON-RPC error to its user, whatever the HTTP
            # status, but hides any other body. The message was never read, so
            # its id isn't known.
            response = JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    # The status again, because an MCP client passes on only this.
                    "error": {
                        "code": INVALID_REQUEST,
                        "message": refused.message,
                        "data": {"status": refused.status},
                    },
                },
                status_code=refused.status,
                headers={"Retry-After": str(FETCH_AT_MOST_EVERY_SECONDS)}
                if refused.status == 503
                else None,
            )
            await response(scope, receive, send)
