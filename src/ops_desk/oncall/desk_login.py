"""How the agent proves to a Desk that it may call it.

A Desk that asks for no login gets none. Otherwise the MCP SDK does the OAuth
work: it finds the Desk's authorization server, registers the agent there, opens
the browser with PKCE and a loopback redirect, checks `state`, and renews the
token when it runs out. It sends a token only to the Desk URL it was issued for,
and only over HTTPS or to this machine.
"""

from __future__ import annotations

import contextlib
import sqlite3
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

NEW_LOGIN_FLAG = "--new-login"

# Shown on the consent page.
_CLIENT_NAME = "ops-desk On-call agent"


class DeskLogin:
    """The login for one Desk. Pass `auth` to the MCP client."""

    def __init__(self, auth: httpx2.Auth) -> None:
        self.auth = auth
        self._may_ask = False
        # None if the login isn't kept, or came from the environment.
        self._kept_in: Path | None = None
        self._forget_first: UserAuth | None = None
        # None if the token came from the environment.
        self._user: UserAuth | None = None

    @classmethod
    def in_browser(
        cls, desk_url: str, kept_in: Path | None, *, may_ask: bool, new_login: bool = False
    ) -> DeskLogin:
        """Use the login kept in `kept_in`, or ask the person at the terminal for a new one.

        With `may_ask` False nobody is there to ask, so a missing login is an error.
        With `new_login`, `prepare` forgets the login for this Desk first.
        """
        # Not encrypted, because the key would have to sit next to it.
        store: OAuthStore = (
            FileOAuthStore(kept_in, encryption_key=None) if kept_in else InMemoryOAuthStore()
        )

        async def ask(auth: UserAuth, challenge: Challenge | None) -> None:
            if not login._may_ask:
                raise AuthorizationRequiredError(
                    "it needs a new login. Run oncall at a terminal to log in,"
                    f" or set {TOKEN_VARIABLE}"
                )
            await authorize_in_browser(auth, challenge)

        app = OAuthApp(_CLIENT_NAME, store=store, authorization_handler=ask)
        user = app.auth(desk_url, user_id="local")
        login = cls(user)
        login._may_ask = may_ask
        login._kept_in = kept_in
        login._forget_first = user if new_login else None
        login._user = user
        return login

    async def prepare(self) -> None:
        """Forget the old login if a new one was asked for. Call it before connecting."""
        if self._forget_first is not None:
            # Other Desks' logins stay. AuthKit is told too, if it can be reached.
            await self._forget_first.delete_tokens()
            self._forget_first = None

    @property
    def is_from_environment(self) -> bool:
        return self._user is None

    async def for_plain_requests(self) -> httpx2.Auth | None:
        """The same login, for requests to this Desk that aren't MCP. None if it asked for none.

        It never opens a browser. The caller must send it to this Desk only.
        """
        if self._user is None:
            return self.auth
        if await self._user.get_tokens() is None:
            return None
        return BearerAuth(self._user.get_access_token)

    def explain(self, error: OAuthError) -> str:
        """What went wrong, and what to do if the kept logins can't be read."""
        if self._kept_in is not None and isinstance(error.__cause__, sqlite3.Error):
            return (
                f"the logins kept in {self._kept_in} can't be used ({error.__cause__})."
                " If that doesn't pass, delete that directory and log in again"
            )
        return str(error)

    def after_refusal(self) -> str:
        """What to do when the Desk knows this account and doesn't let it in."""
        if isinstance(self.auth, BearerAuth):
            return f"The token came from {TOKEN_VARIABLE}."
        kept = f" This login is kept in {self._kept_in}." if self._kept_in else ""
        return (
            "Ask for that id to be added, or use another account: log out of this one in"
            f" the browser, then run oncall again with {NEW_LOGIN_FLAG}.{kept}"
        )

    def stop_asking(self) -> None:
        """From now on, fail instead of opening the browser.

        For when an Investigation has started. Its clock is running, and the
        person who started it may have left. Renewing without them still works.
        """
        self._may_ask = False


def desk_login(
    environment: Mapping[str, str], desk_url: str, *, may_ask: bool, new_login: bool = False
) -> DeskLogin:
    """Log in with the token in the environment if there is one, or else in the browser."""
    token = environment.get(TOKEN_VARIABLE, "").strip()
    if new_login and token:
        raise CannotInvestigateError(f"{NEW_LOGIN_FLAG} does nothing while {TOKEN_VARIABLE} is set")
    if new_login and not may_ask:
        # Before the old login is forgotten: nobody is there to replace it.
        raise CannotInvestigateError(f"{NEW_LOGIN_FLAG} needs a person at a terminal")
    if token:
        _check_issued_for(desk_url, token)
        return DeskLogin(BearerAuth(token))
    try:
        return DeskLogin.in_browser(
            desk_url, _prepared_directory(environment), may_ask=may_ask, new_login=new_login
        )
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


def _prepared_directory(environment: Mapping[str, str]) -> Path | None:
    """Where logins are kept between runs, with nobody else able to read them.

    None if there is no home to write to, as in some containers. The login then
    lasts for this run only.
    """
    directory = login_directory(environment)
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # It and the files may have been there already, with other permissions.
        directory.chmod(0o700)
        files = list(directory.iterdir())
    except OSError:
        return None
    for file in files:
        # One file that can't be changed, or that SQLite has just deleted, is no
        # reason to lose the login: the directory already keeps everyone else out.
        with contextlib.suppress(OSError):
            # `chmod` follows a link, and what it points to isn't ours.
            if file.is_file() and not file.is_symlink():
                file.chmod(0o600)
    return directory


def login_directory(environment: Mapping[str, str]) -> Path:
    # The XDG spec says to ignore a relative path, which also keeps logins from
    # landing in whatever repo the agent is run from.
    configured = Path(environment.get("XDG_STATE_HOME", ""))
    base = configured if configured.is_absolute() else Path.home() / ".local" / "state"
    return base / "ops-desk"
