"""How the agent proves to a Desk that it may call it.

A Desk that asks for no login gets none. Otherwise the MCP SDK does the OAuth
work: it finds the Desk's authorization server, registers the agent there, opens
the browser with PKCE and a loopback redirect, checks `state`, and renews the
token when it runs out. It sends a token only to the Desk URL it was issued for,
and only over HTTPS or to this machine.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import httpx2
import jwt
from mcp.client.oauth import (
    AuthorizationRequiredError,
    BearerAuth,
    Challenge,
    FileOAuthStore,
    InMemoryOAuthStore,
    OAuthApp,
    OAuthError,
    OAuthStore,
    UserAuth,
    authorize_in_browser,
)

from ops_desk.oncall.errors import CannotInvestigateError

TOKEN_VARIABLE = "ONCALL_DESK_TOKEN"

# Shown on the consent page.
_CLIENT_NAME = "ops-desk On-call agent"


class DeskLogin:
    """The login for one Desk. Pass `auth` to the MCP client."""

    def __init__(self, auth: httpx2.Auth) -> None:
        self.auth = auth
        self._may_ask = False

    @classmethod
    def in_browser(cls, desk_url: str, store: OAuthStore, *, may_ask: bool) -> DeskLogin:
        """Use the login in `store`, or ask the person at the terminal for a new one.

        With `may_ask` False nobody is there to ask, so a missing login is an error.
        """

        async def ask(auth: UserAuth, challenge: Challenge | None) -> None:
            if not login._may_ask:
                raise AuthorizationRequiredError(
                    "it needs a new login. Run oncall at a terminal to log in,"
                    f" or set {TOKEN_VARIABLE}"
                )
            await authorize_in_browser(auth, challenge)

        app = OAuthApp(_CLIENT_NAME, store=store, authorization_handler=ask)
        login = cls(app.auth(desk_url, user_id="local"))
        login._may_ask = may_ask
        return login

    def stop_asking(self) -> None:
        """From now on, fail instead of opening the browser.

        For when an Investigation has started. Its clock is running, and the
        person who started it may have left. Renewing without them still works.
        """
        self._may_ask = False


def desk_login(environment: Mapping[str, str], desk_url: str, *, may_ask: bool) -> DeskLogin:
    """Log in with the token in the environment if there is one, or else in the browser."""
    token = environment.get(TOKEN_VARIABLE, "").strip()
    if token:
        _check_issued_for(desk_url, token)
        return DeskLogin(BearerAuth(token))
    try:
        return DeskLogin.in_browser(desk_url, _login_store(environment), may_ask=may_ask)
    except OAuthError as error:
        # The URL is no URL.
        raise CannotInvestigateError(f"can't reach a Desk at {desk_url}: {error}") from error


def _check_issued_for(desk_url: str, token: str) -> None:
    """Refuse to send a token to a Desk it isn't for, such as after changing `--desk`.

    Only the audience is read, and nothing is verified: checking the token is
    the Desk's job. No message here ever contains the token.
    """
    try:
        claims: dict[str, object] = jwt.decode(token, options={"verify_signature": False})
    except jwt.PyJWTError, ValueError, RecursionError:
        # Not chained: the original error can quote the token.
        raise CannotInvestigateError(f"{TOKEN_VARIABLE} is not an access token") from None
    audience = claims.get("aud")
    # A list would also be valid, but AuthKit names one audience.
    if not isinstance(audience, str) or not _same_url(audience, desk_url):
        raise CannotInvestigateError(
            f"{TOKEN_VARIABLE} was not issued for the Desk at {desk_url}, so it won't be sent there"
        )


def _same_url(one: str, other: str) -> bool:
    try:
        # Compared as URLs, so that case and a default port don't matter.
        return httpx2.URL(one.rstrip("/")) == httpx2.URL(other.rstrip("/"))
    except httpx2.InvalidURL:
        return False


def _login_store(environment: Mapping[str, str]) -> OAuthStore:
    """Where logins are kept between runs: a directory only this user can open.

    They are not encrypted, because the key would have to sit next to them.
    """
    directory = login_directory(environment)
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # It may have been there already, with other permissions.
        directory.chmod(0o700)
    except OSError:
        # No home to write to, as in some containers. Log in for this run only.
        return InMemoryOAuthStore()
    return FileOAuthStore(directory, encryption_key=None)


def login_directory(environment: Mapping[str, str]) -> Path:
    # The XDG spec says to ignore a relative path, which also keeps logins from
    # landing in whatever repo the agent is run from.
    configured = Path(environment.get("XDG_STATE_HOME", ""))
    base = configured if configured.is_absolute() else Path.home() / ".local" / "state"
    return base / "ops-desk"
