"""A local stand-in for WorkOS AuthKit, so no test needs WorkOS or the network.

It copies what AuthKit's docs say about MCP clients
(https://workos.com/docs/authkit/mcp and .../authkit/connect/token-claims):
dynamic registration, PKCE, `aud` set to the requested resource, environment-wide
default scopes that every such client gets, and rotating refresh tokens. Signing
keys are generated when it starts and never written anywhere.

CI also runs it next to the Docker image, to call a Desk that has auth on:

    uv run python -m tests.fake_issuer --port 9000 --resource <url>/mcp \\
        --user user_ci --token-file <path>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import anyio
import jwt
import uvicorn
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Route

from tests.serving import free_port, serving

STANDARD_SCOPES = {"openid", "profile", "email", "offline_access"}
TOKEN_SECONDS = 300


class FakeIssuer:
    def __init__(self, url: str, resource: str, user: str = "user_allowed") -> None:
        self.url = url
        self.resource = resource
        # Whoever is at the browser. None: AuthKit has no such account and
        # sign-up is off, so the login goes nowhere.
        self.user: str | None = user
        self.default_scopes = ["lab:read"]
        self.token_seconds = TOKEN_SECONDS
        self.jwks_status = 200
        # Sends the keys this slowly, a little at a time.
        self.jwks_takes_seconds = 0.0
        self.registration_open = True
        # What happened, for tests to look at.
        self.jwks_fetches = 0
        self.registrations: list[dict[str, Any]] = []
        self.authorize_requests: list[dict[str, str]] = []
        self.token_requests: list[dict[str, str]] = []
        # Every secret handed out, to search output for.
        self.secrets: list[str] = []
        self._codes: dict[str, dict[str, str]] = {}
        self._refresh_tokens: dict[str, dict[str, str]] = {}
        self._keys: dict[str, rsa.RSAPrivateKey] = {}
        self.key_id = ""
        self.rotate_key()

    def rotate_key(self) -> None:
        """Sign with a new key from now on, and withdraw the old one."""
        self.key_id = f"key_{secrets.token_hex(4)}"
        self._keys = {self.key_id: rsa.generate_private_key(public_exponent=65537, key_size=2048)}

    @property
    def private_key(self) -> rsa.RSAPrivateKey:
        return self._keys[self.key_id]

    def revoke_refresh_tokens(self) -> None:
        self._refresh_tokens.clear()

    def claims(self, **changes: Any) -> dict[str, Any]:
        """The claims of a good token. A change of None leaves that claim out."""
        now = int(time.time())
        claims: dict[str, Any] = {
            "iss": self.url,
            "aud": self.resource,
            "sub": self.user,
            "client_id": "client_test",
            "sid": "app_consent_test",
            "jti": secrets.token_hex(8),
            "scope": "lab:read",
            "iat": now,
            "exp": now + self.token_seconds,
            **changes,
        }
        return {name: value for name, value in claims.items() if value is not None}

    def token(self, **changes: Any) -> str:
        return self.sign(self.claims(**changes))

    def sign(
        self, claims: dict[str, Any], *, key: Any = None, algorithm: str = "RS256", **header: Any
    ) -> str:
        token = jwt.encode(
            claims,
            self.private_key if key is None else key,
            algorithm=algorithm,
            headers={"kid": self.key_id, "typ": "at+jwt", **header},
        )
        self.secrets.append(token)
        return token

    # --- Its HTTP side ------------------------------------------------------------

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/.well-known/oauth-authorization-server", self._metadata),
                Route("/oauth2/jwks", self._jwks),
                Route("/oauth2/register", self._register, methods=["POST"]),
                Route("/oauth2/authorize", self._authorize),
                Route("/oauth2/token", self._token, methods=["POST"]),
            ]
        )

    async def _metadata(self, _request: Request) -> Response:
        return JSONResponse(
            {
                "issuer": self.url,
                "authorization_endpoint": f"{self.url}/oauth2/authorize",
                "token_endpoint": f"{self.url}/oauth2/token",
                "jwks_uri": f"{self.url}/oauth2/jwks",
                "authorization_response_iss_parameter_supported": True,
                "code_challenge_methods_supported": ["S256"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "response_types_supported": ["code"],
                "scopes_supported": sorted(STANDARD_SCOPES),
                "token_endpoint_auth_methods_supported": ["none", "client_secret_post"],
            }
            | (
                {"registration_endpoint": f"{self.url}/oauth2/register"}
                if self.registration_open
                else {}
            )
        )

    async def _jwks(self, _request: Request) -> Response:
        self.jwks_fetches += 1
        keys = [
            {**json.loads(RSAAlgorithm.to_jwk(key.public_key())), "kid": key_id, "use": "sig"}
            for key_id, key in self._keys.items()
        ]
        if self.jwks_takes_seconds:
            return StreamingResponse(self._slowly(json.dumps({"keys": keys})))
        return JSONResponse({"keys": keys}, status_code=self.jwks_status)

    async def _slowly(self, body: str) -> AsyncGenerator[str]:
        # Spaces in front of JSON mean nothing.
        for _ in range(int(self.jwks_takes_seconds / 0.1)):
            yield " "
            await anyio.sleep(0.1)
        yield body

    async def _register(self, request: Request) -> Response:
        body = await request.json()
        self.registrations.append(body)
        client_id = f"client_{secrets.token_hex(4)}"
        return JSONResponse({**body, "client_id": client_id}, status_code=201)

    async def _authorize(self, request: Request) -> Response:
        asked = dict(request.query_params)
        self.authorize_requests.append(asked)
        scopes = set(asked.get("scope", "").split())
        answer = {"state": asked["state"], "iss": self.url}
        if self.user is None:
            answer |= {"error": "access_denied"}
        elif not scopes <= STANDARD_SCOPES | set(self.default_scopes):
            answer |= {"error": "invalid_scope"}
        elif asked.get("resource") != self.resource:
            answer |= {"error": "invalid_target"}
        else:
            code = secrets.token_hex(16)
            granted = [*self.default_scopes, *sorted(scopes & STANDARD_SCOPES)]
            self._codes[code] = {**asked, "sub": self.user, "granted": " ".join(granted)}
            self.secrets.append(code)
            answer |= {"code": code}
        return RedirectResponse(f"{asked['redirect_uri']}?{urlencode(answer)}", status_code=302)

    async def _token(self, request: Request) -> Response:
        form = {name: str(value) for name, value in (await request.form()).items()}
        self.token_requests.append(form)
        if form["grant_type"] == "refresh_token":
            login = self._refresh_tokens.pop(form["refresh_token"], None)
        else:
            login = self._codes.pop(form["code"], None)
            digest = hashlib.sha256(form["code_verifier"].encode()).digest()
            challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            if login and challenge != login["code_challenge"]:
                login = None
        if login is None or login["client_id"] != form["client_id"]:
            return JSONResponse({"error": "invalid_grant"}, status_code=400)
        refresh_token = secrets.token_hex(24)
        self.secrets.append(refresh_token)
        self._refresh_tokens[refresh_token] = login
        access_token = self.token(
            sub=login["sub"], client_id=login["client_id"], scope=login["granted"]
        )
        return JSONResponse(
            {
                "access_token": access_token,
                "refresh_token": refresh_token,
                "expires_in": self.token_seconds,
                "token_type": "bearer",
            }
        )


@asynccontextmanager
async def running_issuer(resource: str, *, port: int | None = None) -> AsyncGenerator[FakeIssuer]:
    port = port or free_port()
    issuer = FakeIssuer(f"http://127.0.0.1:{port}", resource)
    async with serving(issuer.app(), port):
        yield issuer


def main() -> None:
    parser = argparse.ArgumentParser(prog="fake_issuer")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--resource", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    args = parser.parse_args()
    issuer = FakeIssuer(f"http://127.0.0.1:{args.port}", args.resource, args.user)
    descriptor = os.open(args.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with open(descriptor, "w") as file:
        file.write(issuer.token())
    uvicorn.run(issuer.app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
