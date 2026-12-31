"""`POST /investigations`: where the On-call agent reports what it did (ADR-0008).

Plain HTTP and not an MCP tool, so that every Desk tool stays read-only
(ADR-0002).
"""

from __future__ import annotations

import hashlib

import anyio
import psycopg
from mcp.server.auth.middleware.bearer_auth import (
    AuthenticatedUser,
    BearerAuthBackend,
    RequireAuthMiddleware,
)
from mcp.server.auth.provider import TokenVerifier
from mcp.server.auth.routes import build_resource_metadata_url
from pydantic import AnyHttpUrl, ValidationError
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from ops_desk.desk.access_tokens import AnswerRefusals
from ops_desk.desk.auth import INVESTIGATIONS_WRITE
from ops_desk.desk.database import DATABASE_VARIABLE, describe
from ops_desk.desk.investigation_report import (
    MAX_REPORT_BYTES,
    MAX_REPORT_VALUES,
    REPORT_VERSION,
    InvestigationReport,
    ReportedIncident,
    has_too_many_values,
)
from ops_desk.desk.investigation_store import InvestigationStore, ReportConflictError
from ops_desk.desk.request_log import note_refusal
from ops_desk.lab.backend import LabBackend
from ops_desk.lab.errors import NotModeledError
from ops_desk.logs import get_logger

_log = get_logger(__name__)

INVESTIGATIONS_PATH = "/investigations"

# For the whole body, so a slow trickle can't hold up the next report for long, and
# for each wait within it, because a client that has stalled is unlikely to go on.
READ_TIMEOUT_SECONDS = 30
STALL_TIMEOUT_SECONDS = 5

NO_AUTH = (
    "This Desk doesn't store Investigations, because it runs without auth and so"
    " can't tell who reported one."
)
NO_DATABASE = f"This Desk doesn't store Investigations: {DATABASE_VARIABLE} is not set."


def why_not_storing(store: InvestigationStore | None, *, has_auth: bool) -> str | None:
    """The one place that decides it: storing takes both auth and a database."""
    if not has_auth:
        return NO_AUTH
    return NO_DATABASE if store is None else None


def investigations_route(
    lab: LabBackend,
    store: InvestigationStore | None,
    verifier: TokenVerifier | None,
    resource: str,
) -> Route:
    """The route, behind the same token checks as the MCP endpoint.

    `verifier` is None if the Desk has no auth. `resource` is what tokens are issued for.
    """
    why_not = why_not_storing(store, has_auth=verifier is not None)
    endpoint: ASGIApp
    if why_not is not None:
        endpoint = _NotStoring(why_not)
    else:
        assert store is not None
        endpoint = _StoreReports(lab, store)
    checks: list[Middleware] = []
    if verifier is not None:
        resource_url = AnyHttpUrl(resource)
        checks = [
            Middleware(AnswerRefusals),
            Middleware(
                AuthenticationMiddleware,
                backend=BearerAuthBackend(verifier, resource_server_url=resource_url),
            ),
            Middleware(
                RequireAuthMiddleware,
                # Asked for only where it is advertised. Without storage, a
                # "missing scope" would send people off to log in for nothing.
                required_scopes=[] if why_not else [INVESTIGATIONS_WRITE],
                resource_metadata_url=build_resource_metadata_url(resource_url),
            ),
        ]
    return Route(
        INVESTIGATIONS_PATH,
        endpoint,
        methods=["POST"],
        middleware=checks,
    )


class _NotStoring:
    """Says why. 501 and not 503, because trying again can't help."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await _refusal(501, self._reason)(scope, receive, send)


class _StoreReports:
    def __init__(self, lab: LabBackend, store: InvestigationStore) -> None:
        self._lab = lab
        self._store = store
        # One report at a time, because the machine has 256 MB.
        self._turn = anyio.Lock()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with self._turn:
            response = await self._answer(Request(scope, receive))
        await response(scope, receive, send)

    async def _answer(self, request: Request) -> Response:
        body = await _body_of(request)
        if isinstance(body, Response):
            return body
        if has_too_many_values(body):
            return _refusal(413, f"A report can have at most {MAX_REPORT_VALUES} values.")
        try:
            report = InvestigationReport.model_validate_json(body)
        except ValidationError as error:
            return _refusal(422, f"Not a valid report: {_problems(error)}")
        if not self._is_ours(report.incident):
            # Such as when the Desk was given another Scenario part way.
            # Storing it would file the Investigation under the wrong one.
            return _refusal(409, "That Incident isn't one this Desk has now.")
        return await self._save(report, _reporter(request), hashlib.sha256(body).digest())

    def _is_ours(self, reported: ReportedIncident) -> bool:
        try:
            ours = self._lab.get_incident(reported.id)
        except NotModeledError:
            return False
        return (ours.id, ours.summary, ours.fired_at, ours.subject) == (
            reported.id,
            reported.summary,
            reported.fired_at,
            reported.subject,
        )

    async def _save(self, report: InvestigationReport, reported_by: str, sha256: bytes) -> Response:
        try:
            stored = await self._store.save(report, reported_by=reported_by, sha256=sha256)
        except ReportConflictError:
            return _refusal(409, "A different report with this report_id is already stored.")
        except psycopg.DataError as error:
            # Passed every check here, and Postgres still can't hold it.
            _log.warning("report not storable", reason=describe(error))
            return _refusal(422, "The report has a value that can't be stored.")
        except (psycopg.Error, TimeoutError) as error:
            reason = describe(error) if isinstance(error, psycopg.Error) else "timed out"
            _log.error("storage not available", reason=reason)
            note_refusal("storage not available", error)
            return _refusal(503, "The Desk can't reach its storage at the moment. Try again.")
        # The id and nothing else. The agent mustn't learn the Scenario.
        return JSONResponse({"id": str(stored.id)}, status_code=201 if stored.is_new else 200)


async def _body_of(request: Request) -> bytes | Response:
    """Read the body, giving up as soon as it is too large or too slow."""
    too_large = _refusal(413, f"A report can be at most {MAX_REPORT_BYTES} bytes.")
    declared = request.headers.get("Content-Length", "")
    if declared.isdecimal() and int(declared) > MAX_REPORT_BYTES:
        return too_large
    body = bytearray()
    try:
        with (
            anyio.fail_after(READ_TIMEOUT_SECONDS),
            anyio.fail_after(STALL_TIMEOUT_SECONDS) as stall,
        ):
            async for chunk in request.stream():
                stall.deadline = anyio.current_time() + STALL_TIMEOUT_SECONDS
                body += chunk
                if len(body) > MAX_REPORT_BYTES:
                    return too_large
    except TimeoutError:
        return _refusal(408, "The report took too long to arrive.")
    except ClientDisconnect:
        # Nobody is there to read this.
        return _refusal(400, "The report didn't arrive in full.")
    return bytes(body)


def _reporter(request: Request) -> str:
    """The token's user id. Never anything from the body."""
    user = request.user
    assert isinstance(user, AuthenticatedUser)
    assert user.access_token.subject
    return user.access_token.subject


def _problems(error: ValidationError) -> str:
    """The first few, by field. Never the values: they could be long or private."""
    if error.error_count() > 100:
        # Listing them would take more memory than the report did.
        return f"{error.error_count()} fields are wrong"
    problems = error.errors(include_input=False, include_url=False, include_context=False)
    if any(problem["loc"] == ("version",) for problem in problems):
        return f"this Desk reads version {REPORT_VERSION} of the report"
    return "; ".join(
        f"{'.'.join(str(part) for part in problem['loc'])[:200] or 'report'}: {problem['msg']}"
        for problem in problems[:5]
    )


def _refusal(status: int, detail: str) -> JSONResponse:
    # The shape FastAPI gives its own errors.
    return JSONResponse({"detail": detail}, status_code=status)
