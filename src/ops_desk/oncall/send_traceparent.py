"""How the Desk's log lines get the On-call agent's trace ID."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import httpx2

from ops_desk import tracing


class SendTraceparent(httpx2.Auth):
    """Adds the current span to each request to the Desk, as the header `traceparent`.

    The MCP SDK puts the same span in the message, but the Desk logs requests that it
    refuses before reading one. This wraps the login because that is where the SDK's
    client lets a request be changed. The login's own requests, to other servers,
    don't get the header.
    """

    def __init__(self, login: httpx2.Auth) -> None:
        self._login = login
        self.requires_request_body = login.requires_request_body
        self.requires_response_body = login.requires_response_body

    def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        if header := tracing.traceparent():
            request.headers["traceparent"] = header
        return self._login.async_auth_flow(request)


def with_traceparent(login: httpx2.Auth | None) -> httpx2.Auth | None:
    """`login`, sending the header too if tracing is on. `httpx2.Auth()` is no login."""
    return SendTraceparent(login or httpx2.Auth()) if tracing.is_on() else login
