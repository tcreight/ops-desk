"""Who may call the Desk: its scopes, its auth settings and when it may serve without any.

The Desk is only an OAuth resource server (ADR-0005). It checks access tokens
that WorkOS AuthKit issued and stores none of them. The check itself is in
`access_tokens.py`.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

# Every Lab tool needs this one. It is checked on the whole MCP endpoint, so a
# tool added later needs it too without anyone remembering to say so.
LAB_READ = "lab:read"
# For storing Investigations (#11). Nothing uses it yet. No MCP tool will through
# Phases 1 to 3, because every tool is read-only (ADR-0002).
INVESTIGATIONS_WRITE = "investigations:write"

type AuthMode = Literal["required", "off"]

_USER_ID = re.compile(r"[A-Za-z0-9_-]+")


class AuthSettingsError(ValueError):
    """The auth settings don't add up. The message names the ones to change."""


@dataclass(frozen=True)
class AuthSettings:
    """What the Desk needs to know to check a token. None of it is secret."""

    # The AuthKit domain, as it appears in a token's `iss`.
    issuer: str
    # The Desk's address as clients see it, without a path.
    public_url: str
    # WorkOS user ids. The Desk's own allowlist, on top of AuthKit's sign-up
    # setting: that is a single switch, and flipping it must not open the Desk.
    allowed_users: frozenset[str]

    @property
    def jwks_url(self) -> str:
        # From https://workos.com/docs/authkit/mcp#token-verification.
        return f"{self.issuer}/oauth2/jwks"


def choose_auth(
    mode: AuthMode | None,
    *,
    issuer: str,
    public_url: str,
    allowed_users: Sequence[str],
    listen_on: str,
    allowed_hosts: Sequence[str],
) -> AuthSettings | None:
    """Return the settings to check tokens with, or None to serve without auth.

    Without auth, a Desk may be reachable from other machines only if `mode` is
    "off", so nobody gets there by leaving something out.
    """
    if mode == "off":
        if issuer or allowed_users:
            raise AuthSettingsError(
                "DESK_AUTH is off, but DESK_AUTH_ISSUER or DESK_ALLOWED_USERS is set; "
                "unset one or the other"
            )
        return None
    if mode == "required" or issuer or public_url or allowed_users:
        required = {
            "DESK_AUTH_ISSUER": issuer,
            "DESK_PUBLIC_URL": public_url,
            "DESK_ALLOWED_USERS": allowed_users,
        }
        if missing := [name for name, value in required.items() if not value]:
            raise AuthSettingsError(
                f"auth is only partly configured; also set {', '.join(missing)}"
            )
        return AuthSettings(
            issuer=_origin("DESK_AUTH_ISSUER", issuer),
            public_url=_origin("DESK_PUBLIC_URL", public_url),
            allowed_users=_user_ids(allowed_users),
        )
    if reachable_by_others(listen_on, allowed_hosts):
        raise AuthSettingsError(
            "refusing to serve other machines without auth. Set DESK_AUTH_ISSUER, "
            "DESK_PUBLIC_URL and DESK_ALLOWED_USERS, or set DESK_AUTH=off to let anyone in"
        )
    return None


def reachable_by_others(listen_on: str, allowed_hosts: Sequence[str]) -> bool:
    """Whether machines other than this one could reach a Desk with these settings."""
    return not _is_loopback(listen_on) or bool(allowed_hosts)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _origin(name: str, url: str) -> str:
    """Check that `url` is only a scheme and a host, and safe to trust."""
    problem = f"{name} must look like https://name.example, with no path"
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as error:
        raise AuthSettingsError(problem) from error
    host = parts.hostname
    if not host or parts.path not in ("", "/") or parts.query or parts.fragment or "@" in url:
        raise AuthSettingsError(problem)
    # Over plain HTTP anyone on the way could swap the signing keys or read a
    # token. On this machine there is no way, which is what the tests use.
    if parts.scheme != "https" and not (parts.scheme == "http" and _is_loopback(host)):
        raise AuthSettingsError(f"{name} must use https")
    # Rebuilt, because tokens are compared with it character by character.
    bracketed = f"[{host}]" if ":" in host else host
    is_default_port = port in (None, 443 if parts.scheme == "https" else 80)
    return f"{parts.scheme}://{bracketed}" + ("" if is_default_port else f":{port}")


def _user_ids(users: Sequence[str]) -> frozenset[str]:
    if not all(_USER_ID.fullmatch(user) for user in users):
        # Doesn't quote the value: it is probably somebody's email address.
        raise AuthSettingsError(
            "DESK_ALLOWED_USERS takes WorkOS user ids (user_...), not email addresses: "
            "an access token carries only the id"
        )
    return frozenset(users)
