"""One log line for each request to the Desk, instead of uvicorn's access log.

uvicorn's line has the path as the caller sent it, query string and all, and
doesn't know why a request was refused.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection
from contextvars import ContextVar
from dataclasses import dataclass

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ops_desk.logs import get_logger

_log = get_logger(__name__)

_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
# 421 is the MCP SDK's answer to a hostname it doesn't know.
_REFUSALS = (401, 403, 421, 503)
# Stands in for anything only the caller could have come up with.
OTHER = "(other)"


@dataclass
class _Answer:
    """What is known so far about how the current request ends."""

    # None if the caller left before there was an answer.
    status: int | None = None
    lacks_scope: bool = False
    # Set by `note_path`: the path as it is in the routes, such as `/replay/{id}`.
    path: str | None = None
    # Set by `note_refusal`.
    reason: str | None = None
    error_type: str | None = None


_answer: ContextVar[_Answer | None] = ContextVar("answer", default=None)


def note_refusal(reason: str, error: Exception | None = None) -> None:
    """Say why the current request is being refused. `reason` must be fixed text."""
    if (answer := _answer.get()) is not None:
        answer.reason = reason
        answer.error_type = type(error).__name__ if error is not None else None


def note_path(path: str) -> None:
    """Log the current request under `path`, which must be the route's own fixed text."""
    if (answer := _answer.get()) is not None:
        answer.path = path


class LogRequests:
    """ASGI middleware. Goes outside everything that can refuse a request.

    Only paths in `known_paths` are logged as they are. The rest is up to the
    caller, and may be a token pasted in the wrong place. A route with a parameter
    in its path calls `note_path`, so that the log has the route without the value. A health check that
    passes (`quiet_path`) isn't logged: there is one every 30 seconds.
    """

    def __init__(self, app: ASGIApp, known_paths: Collection[str], quiet_path: str) -> None:
        self._app = app
        self._known_paths = known_paths
        self._quiet_path = quiet_path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        # `note_refusal` fills this in. Setting the variable itself further in
        # might not reach out here.
        answer = _Answer()
        token = _answer.set(answer)

        async def watch(message: Message) -> None:
            if message["type"] == "http.response.start":
                answer.status = message["status"]
                challenge = Headers(raw=message.get("headers", [])).get("www-authenticate", "")
                answer.lacks_scope = 'error="insufficient_scope"' in challenge
            await send(message)

        # Kept from before the routers, which may change them.
        method, path = scope["method"], scope["path"]
        started = time.monotonic()
        try:
            await self._app(scope, receive, watch)
        except Exception:
            # Starlette answers 500 further out, and uvicorn logs the exception.
            answer.status = answer.status or 500
            raise
        finally:
            _answer.reset(token)
            if not (path == self._quiet_path and answer.status == 200):
                _log.log(
                    _level(answer.status),
                    "request",
                    method=method if method in _METHODS else OTHER,
                    path=answer.path or (path if path in self._known_paths else OTHER),
                    status=answer.status,
                    seconds=round(time.monotonic() - started, 4),
                    **_why_refused(answer, Headers(scope=scope)),
                )


def _why_refused(answer: _Answer, headers: Headers) -> dict[str, str]:
    if answer.status not in _REFUSALS:
        return {}
    why = {"reason": answer.reason or _reason(answer.status, headers, answer.lacks_scope)}
    if answer.error_type is not None:
        why["error_type"] = answer.error_type
    return why


def _reason(status: int, headers: Headers, lacks_scope: bool) -> str:
    """Why the MCP SDK refused. It answers these itself and doesn't tell us."""
    if status == 401:
        scheme = headers.get("authorization", "").partition(" ")[0].lower()
        if not scheme:
            return "no token"
        return "invalid token" if scheme == "bearer" else "not a bearer token"
    if lacks_scope:
        return "insufficient scope"
    if status == 421:
        return "host not allowed"
    if status == 403 and "origin" in headers:
        return "origin not allowed"
    return "not known"


def _level(status: int | None) -> int:
    # A 501 is a Desk without storage, saying so.
    if status is not None and status >= 500 and status not in (501, 503):
        return logging.ERROR
    # A 404 is routine on a public address, where scanners come by all day.
    return logging.WARNING if status in _REFUSALS else logging.INFO
