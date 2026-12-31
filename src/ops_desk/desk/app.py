"""The Desk's web app: FastAPI with the MCP server's endpoint at `/mcp`."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route

from ops_desk import tracing
from ops_desk.desk.access_tokens import AnswerRefusals, AuthKitTokenVerifier, SigningKeys
from ops_desk.desk.auth import AuthSettings
from ops_desk.desk.investigation_reader import InvestigationReader
from ops_desk.desk.investigation_routes import investigations_route, why_not_storing
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.desk.mcp_server import build_mcp_server
from ops_desk.desk.replay_pages import replay_routes
from ops_desk.desk.request_log import LogRequests
from ops_desk.desk.request_trace import TraceRequests
from ops_desk.lab.backend import LabBackend

MCP_PATH = "/mcp"
HEALTH_PATH = "/health"

# The names a local Desk answers to, on any port.
_LOCAL_HOSTS = ("127.0.0.1:*", "localhost:*", "[::1]:*")


def _transport_security(allowed_hosts: Sequence[str]) -> TransportSecuritySettings:
    """Accept only requests addressed to this machine or to one of `allowed_hosts`.

    This is the MCP SDK's protection against DNS rebinding: a web page that
    points its own hostname at a Desk still sends that hostname in the Host
    header, and is refused with a 421. The SDK can't tell which public name the
    Desk is deployed under, so that name has to be configured.

    Browser origins stay local only. MCP clients that aren't web pages send no
    Origin header, so they are unaffected.
    """
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[*_LOCAL_HOSTS, *allowed_hosts],
        allowed_origins=[f"http://{host}" for host in _LOCAL_HOSTS],
    )


def create_app(
    lab: LabBackend,
    *,
    allowed_hosts: Sequence[str] = (),
    auth: AuthSettings | None = None,
    store: InvestigationStore | None = None,
) -> FastAPI:
    """Build the Desk over `lab`. The Desk reaches the Lab only through it (ADR-0001).

    `allowed_hosts` are the public hostnames it is reached by, besides localhost.
    Without `auth`, anyone who can reach the Desk can use its tools; whether
    that is acceptable is decided in `auth.choose_auth`. Without `store`, or
    without `auth`, it stores no Investigations. The replay pages need only `store`.
    """
    # RFC 8707's resource: AuthKit puts it in a token's `aud`. Built from the
    # configured URL, never from the request, which reaches the Desk from Fly's
    # proxy as plain HTTP.
    resource = f"{auth.public_url}{MCP_PATH}" if auth else ""
    # One verifier for both endpoints, so they share the signing keys and the
    # limit on fetching them.
    verifier = AuthKitTokenVerifier(auth, resource, SigningKeys(auth.jwks_url)) if auth else None
    mcp_server = build_mcp_server(
        lab,
        auth,
        resource,
        verifier,
        stores_investigations=why_not_storing(store, has_auth=auth is not None) is None,
    )
    # Stateless JSON: the Desk never pushes messages to a client, and every
    # call is a pure read of a frozen Lab (ADR-0003). With no session state,
    # any Desk instance can answer any request.
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        json_response=True,
        transport_security=_transport_security(allowed_hosts),
    )
    # Goes outside the SDK's own middleware, which is where refusals come from.
    mcp_app.add_middleware(AnswerRefusals)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        # Starlette never runs a mounted app's lifespan, so the outer app has
        # to start the SDK's session manager itself.
        # The last spans are sent here because this is the last code that runs: on a
        # signal, uvicorn ends the process itself, before `uvicorn.run` returns.
        with tracing.flushed_at_the_end():
            async with mcp_server.session_manager.run():
                yield

    app = FastAPI(title="ops-desk", lifespan=lifespan)

    # Register the Desk's own HTTP routes here, ABOVE the mount: the mount
    # below catches every path no earlier route matched.

    # Outside the SDK app on purpose: neither its Host check nor its auth
    # applies, so Fly can call this on the machine's private
    # address with no token. The Lab is loaded before the Desk starts serving,
    # so answering at all means it is ready.
    @app.get(HEALTH_PATH)
    async def health() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    app.router.routes.append(investigations_route(lab, store, verifier, resource))
    # For anybody, without a login, whether or not the Desk has auth. They only read.
    app.router.routes += replay_routes(InvestigationReader(store.database) if store else None)

    # The whole SDK app is mounted at the root, not at MCP_PATH. Mounting at
    # MCP_PATH makes `POST /mcp` answer 307 to `/mcp/`, which breaks clients
    # that don't follow a redirect on POST. Mounting the SDK app intact (rather
    # than copying its routes) also keeps its auth middleware and the OAuth
    # metadata route it adds under /.well-known.
    app.mount("/", mcp_app)

    routes = (route for route in (*app.routes, *mcp_app.routes) if isinstance(route, Route))
    app.add_middleware(
        LogRequests, known_paths={route.path for route in routes}, quiet_path=HEALTH_PATH
    )
    app.add_middleware(TraceRequests)
    return app
