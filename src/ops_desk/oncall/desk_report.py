"""Report an Investigation back to its Desk, which owns all storage (ADR-0004).

The body is the agent's own record, plus a version and an id. The Desk has its
own model of it, in `ops_desk.desk.investigation_report`, and
tests/test_investigations.py sends what this module builds to a real Desk.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast
from uuid import UUID, uuid4

import httpx2
from mcp.client.oauth import OAuthError
from pydantic_core import to_json

from ops_desk.logs import get_logger
from ops_desk.oncall.desk_login import NEW_LOGIN_FLAG, TOKEN_VARIABLE, DeskLogin
from ops_desk.oncall.records import Investigation

_log = get_logger(__name__)

REPORT_VERSION = 1

# For one attempt. Longer than the Desk gives its database, so that its answer arrives.
TIMEOUT_SECONDS = 40
# For all of them. The person already has the Finding, and is waiting for the prompt.
TOTAL_TIMEOUT_SECONDS = 60
# A Desk that is awake answers well before this.
SAY_SO_AFTER_SECONDS = 3
# The waits before trying again. The Desk or its database may be starting up.
RETRY_AFTER_SECONDS = (1.0, 4.0)
# An answer to these may be different next time. 500 is not one: it is a bug.
_WORTH_RETRYING = (408, 429, 502, 503, 504)
# These come from something in front of the Desk, which may have passed the report on.
_ANSWER_LOST = (502, 504)


@dataclass(frozen=True)
class ReportOutcome:
    """What became of the report. `message` is for whoever ran the agent."""

    # "no_storage": the Desk stores nothing, which is fine. "failed": it should have, and
    # as far as the agent knows it didn't.
    status: Literal["stored", "no_storage", "failed"]
    message: str


def report_url(desk_url: str) -> httpx2.URL:
    """Next to the MCP endpoint, on the same Desk."""
    return httpx2.URL(desk_url.rstrip("/")).join("investigations")


def report_body(investigation: Investigation, report_id: UUID) -> bytes:
    record = investigation.model_dump(mode="json")
    return to_json({"version": REPORT_VERSION, "report_id": report_id, **record})


def report_to_desk(
    investigation: Investigation,
    desk_url: str,
    login: DeskLogin,
    on_wait: Callable[[], None] = lambda: None,
) -> ReportOutcome:
    """Send it, and say how that went. Never raises: the Finding is already out.

    `on_wait` is called once if it takes more than a moment.

    It isn't part of the Investigation's trace. That ends with the Finding, as its
    Time to diagnose does, and storing the record isn't part of either.
    """
    outcome = _try_to_report(investigation, desk_url, login, on_wait)
    # At info even if it failed: the command tells the person that in plain text.
    _log.info("investigation reported", outcome=outcome.status)
    return outcome


def _try_to_report(
    investigation: Investigation, desk_url: str, login: DeskLogin, on_wait: Callable[[], None]
) -> ReportOutcome:
    attempts = _Attempts()

    async def within_the_limit() -> ReportOutcome:
        # Dropped with the event loop if the answer comes sooner.
        asyncio.get_running_loop().call_later(SAY_SO_AFTER_SECONDS, on_wait)
        async with asyncio.timeout(TOTAL_TIMEOUT_SECONDS):
            return await _report(investigation, desk_url, login, attempts)

    try:
        return asyncio.run(within_the_limit())
    except TimeoutError:
        return _maybe_stored(f"no answer from the Desk at {desk_url} in {TOTAL_TIMEOUT_SECONDS} s")
    except KeyboardInterrupt:
        return _maybe_stored("interrupted before the Desk confirmed it")
    except OAuthError as error:
        return attempts.refused(_about_the_login(error, login))
    except httpx2.TransportError as error:
        return _maybe_stored(f"can't reach the Desk at {desk_url}: {str(error) or 'no answer'}")
    except Exception as error:
        # The type only. There's no telling what an unexpected error quotes.
        return attempts.refused(f"unexpected {type(error).__name__}")


@dataclass
class _Attempts:
    """What the attempts so far say about whether the Desk has the report."""

    # At least one may have reached it, and its answer didn't come back.
    answer_lost: bool = False

    def refused(self, reason: str) -> ReportOutcome:
        """The last attempt was refused, which says nothing about an earlier one."""
        return _maybe_stored(reason) if self.answer_lost else _not_stored(reason)


async def _report(
    investigation: Investigation, desk_url: str, login: DeskLogin, attempts: _Attempts
) -> ReportOutcome:
    # Made once, before the first attempt. The Desk stores one report per id, so
    # an attempt whose answer was lost isn't stored twice.
    body = report_body(investigation, uuid4())
    # Redirects aren't followed, so the token and the record go to this Desk only.
    async with httpx2.AsyncClient(
        auth=await login.for_plain_requests(), timeout=TIMEOUT_SECONDS, follow_redirects=False
    ) as client:
        for wait in (*RETRY_AFTER_SECONDS, None):
            try:
                response = await client.post(
                    report_url(desk_url),
                    content=body,
                    headers={"Content-Type": "application/json"},
                )
            except httpx2.TransportError:
                attempts.answer_lost = True
                if wait is None:
                    raise
            else:
                if response.status_code in _ANSWER_LOST:
                    attempts.answer_lost = True
                if wait is None or response.status_code not in _WORTH_RETRYING:
                    return _outcome(response, attempts)
            await asyncio.sleep(wait)
    raise AssertionError("the last attempt returns or raises")


def _outcome(response: httpx2.Response, attempts: _Attempts) -> ReportOutcome:
    said = _message_in(response)
    match response.status_code:
        case 200 | 201:
            return ReportOutcome("stored", f"stored on the Desk as Investigation {said}")
        case 501:
            return ReportOutcome("no_storage", f"not stored. {said}")
        case 404 | 405:
            # Some other MCP server, or a Desk from before it stored anything.
            return ReportOutcome(
                "no_storage", "not stored. This Desk doesn't store Investigations."
            )
        case status:
            return attempts.refused(f"the Desk answered {status}: {said}")


def _message_in(response: httpx2.Response) -> str:
    """The Desk's own words, wherever this kind of answer keeps them."""
    try:
        body = response.json()
    except ValueError:
        body = None
    fields = cast(dict[str, Any], body) if isinstance(body, dict) else {}
    # A refused token gets a JSON-RPC error, as on the MCP endpoint.
    error = fields.get("error")
    refusal = cast(dict[str, Any], error).get("message") if isinstance(error, dict) else None
    said = fields.get("id") or fields.get("detail") or refusal
    return said if isinstance(said, str) else "no reason given"


def _about_the_login(error: OAuthError, login: DeskLogin) -> str:
    challenge = getattr(error, "challenge", None)
    if challenge is not None and challenge.insufficient_scope:
        needed = " ".join(challenge.scopes) or "another scope"
        if login.is_from_environment:
            return f"the token in {TOKEN_VARIABLE} doesn't have the scope {needed}"
        return (
            f"this login doesn't have the scope {needed}. It may be older than the Desk's"
            f" storage: run oncall again with {NEW_LOGIN_FLAG} to log in again"
        )
    return f"the login to the Desk stopped working: {login.explain(error)}"


def _maybe_stored(reason: str) -> ReportOutcome:
    """For when an answer was lost. The report may have arrived all the same."""
    return ReportOutcome("failed", f"THE INVESTIGATION MAY NOT HAVE BEEN STORED: {reason}")


def _not_stored(reason: str) -> ReportOutcome:
    return ReportOutcome("failed", f"THE INVESTIGATION WAS NOT STORED: {reason}")
