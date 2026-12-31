"""The public replay pages: `GET /replay` and what is under it.

Anybody may read them, without a login, and nobody can change anything through them.
They only read, and Postgres enforces that (`investigation_reader.py`).

Two things are shared with the MCP tools and must not be used up here: a machine with
256 MB, and a database that sleeps when nobody needs it. So one page is made at a time,
off the event loop, from a limited amount of data, and is kept for a while afterwards.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import re
import time
import zlib
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, cast
from uuid import UUID

import anyio
import psycopg
from jinja2 import Environment, PackageLoader, StrictUndefined
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from ops_desk.desk import replay_view
from ops_desk.desk.database import describe
from ops_desk.desk.investigation_reader import InvestigationReader
from ops_desk.desk.request_log import note_path, note_refusal
from ops_desk.logs import get_logger

_log = get_logger(__name__)

LIST_PATH = "/replay"
DETAIL_PATH = "/replay/{investigation_id}"
TOOL_CALL_PATH = "/replay/{investigation_id}/tool-calls/{position}"
_ANYTHING_ELSE = "/replay/{rest:path}"

# For one page, waiting for its turn included. Neon usually wakes in under a second.
PAGE_TIMEOUT_SECONDS = 9
# How long a page is used before it is read again, here and in browsers. The list
# changes when an Investigation is stored. An Investigation never does, unless the
# maintainer deletes it.
LIST_LASTS_SECONDS = 60
INVESTIGATION_LASTS_SECONDS = 600
# What is kept takes at most the product of these: 8 MB. A usual page takes about 10 kB.
MOST_PAGES_KEPT = 32
LARGEST_PAGE_KEPT = 256 * 1024
# A page is unpacked this much at a time, for whoever doesn't take it compressed.
PIECE_BYTES = 64 * 1024
# Skipping rows takes the database longer the further back it goes.
LAST_PAGE = 500

# Only the form the Desk itself writes, so each Investigation has one address.
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_NUMBER = re.compile(r"[1-9][0-9]{0,3}")

_STYLE = (files("ops_desk.desk") / "replay_assets" / "style.css").read_text(encoding="utf-8")
_STYLE_HASH = base64.b64encode(hashlib.sha256(_STYLE.encode()).digest()).decode()

# Nothing may load or run but the one style sheet, which is in the page, and the icon.
# So even markup that got past the escaping could do nothing.
SECURITY_HEADERS: Mapping[str, str] = {
    "Content-Security-Policy": (
        f"default-src 'none'; style-src 'sha256-{_STYLE_HASH}'; img-src data:;"
        " base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), geolocation=(), microphone=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}

_templates = Environment(
    loader=PackageLoader("ops_desk.desk", "replay_assets"),
    autoescape=True,
    # A misspelt name is an error, not an empty space on the page.
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)
# Jinja's own types for these two only allow what it comes with.
cast(dict[str, Any], _templates.filters).update(
    cost=replay_view.cost,
    day=replay_view.day,
    duration=replay_view.duration,
    moment=replay_view.moment,
    shortened=replay_view.shortened,
)
cast(dict[str, Any], _templates.globals).update(
    style=_STYLE,
    list_path=LIST_PATH,
    chart_width=replay_view.CHART_WIDTH,
    chart_height=replay_view.CHART_HEIGHT,
)
# Loaded here so that a file missing from the package stops the Desk at the start.
_LIST = _templates.get_template("list.html")
_DETAIL = _templates.get_template("detail.html")
_MESSAGE = _templates.get_template("message.html")


@dataclass(frozen=True)
class _Page:
    """An answer, compressed. That makes these pages about three times smaller."""

    compressed: bytes
    # Before compressing.
    size: int
    status: int = 200
    media_type: str = "text/html"
    # How long it may be used again. 0 is for this request only.
    lasts_seconds: int = 0


def _page(
    text: str, *, status: int = 200, media_type: str = "text/html", lasts_seconds: int = 0
) -> _Page:
    body = text.encode()
    compressed = gzip.compress(body, compresslevel=5)
    return _Page(compressed, len(body), status, media_type, lasts_seconds)


async def _unpacked(page: _Page) -> AsyncGenerator[bytes]:
    """The page in pieces, each made when the visitor has taken the one before.

    A few kB can unpack to megabytes. A whole copy for each slow visitor would fill
    the machine's memory.
    """
    unpacker = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)  # 16 means gzip.
    rest = page.compressed
    while piece := unpacker.decompress(rest, PIECE_BYTES):
        yield piece
        rest = unpacker.unconsumed_tail


def _message(status: int, title: str, text: str, *, try_again: bool = False) -> _Page:
    return _page(_MESSAGE.render(title=title, text=text, try_again=try_again), status=status)


_NOTHING_HERE = _message(404, "Nothing here", "There is no Investigation at this address.")
_NOT_ALLOWED = _message(405, "Read-only", "These pages can only be read.")
_NO_STORAGE = _message(
    501,
    "No Investigations here",
    "This Desk runs without a database, so it keeps no Investigations to replay."
    " Its tools work all the same.",
)
_NOT_NOW = _message(
    503,
    "Not available at the moment",
    "The Investigations can’t be read right now. Their database sleeps when nobody needs it"
    " and may still be waking up.",
    try_again=True,
)


class _KeptPages:
    """The last pages made, so that a link many people open is read from Postgres once."""

    def __init__(self) -> None:
        self._pages: OrderedDict[str, tuple[float, _Page]] = OrderedDict()

    def get(self, key: str) -> _Page | None:
        until, page = self._pages.get(key, (0.0, None))
        if time.monotonic() >= until:
            self._pages.pop(key, None)
            return None
        self._pages.move_to_end(key)
        return page

    def keep(self, key: str, page: _Page) -> None:
        if not page.lasts_seconds or len(page.compressed) > LARGEST_PAGE_KEPT:
            return
        self._pages[key] = (time.monotonic() + page.lasts_seconds, page)
        self._pages.move_to_end(key)
        if len(self._pages) > MOST_PAGES_KEPT:
            self._pages.popitem(last=False)


def replay_routes(reader: InvestigationReader | None) -> list[Route]:
    """Every route of the pages. `reader` is None on a Desk without a database."""
    pages = _ReplayPages(reader)
    return [
        # In this order: the last one matches everything.
        Route(path, _ReadOnly(path, answer))
        for path, answer in (
            (LIST_PATH, pages.newest),
            (DETAIL_PATH, pages.investigation),
            (TOOL_CALL_PATH, pages.tool_call),
            (_ANYTHING_ELSE, pages.nothing),
        )
    ]


class _ReadOnly:
    """Answers GET and HEAD, and puts the security headers on every answer.

    An app and not a function: Starlette would answer other methods itself, without
    the headers.
    """

    def __init__(self, path: str, answer: Callable[[Request], Awaitable[_Page]]) -> None:
        self._path = path
        self._answer = answer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The log gets the kind of page. Which one somebody looked at is their business.
        note_path(self._path)
        request = Request(scope, receive)
        reads = request.method in ("GET", "HEAD")
        page = await self._answer(request) if reads else _NOT_ALLOWED
        headers = {
            **SECURITY_HEADERS,
            "Cache-Control": f"public, max-age={page.lasts_seconds}"
            if page.lasts_seconds
            else "no-store",
            "Vary": "Accept-Encoding",
        }
        if page.status == 405:
            headers["Allow"] = "GET, HEAD"
        if page.status == 503:
            headers["Retry-After"] = "5"
        media_type = f"{page.media_type}; charset=utf-8"
        if "gzip" in request.headers.get("Accept-Encoding", ""):
            headers["Content-Encoding"] = "gzip"
            response = Response(page.compressed, page.status, headers, media_type)
        else:
            headers["Content-Length"] = str(page.size)
            if request.method == "HEAD":
                response = Response(None, page.status, headers, media_type)
            else:
                response = StreamingResponse(_unpacked(page), page.status, headers, media_type)
        await response(scope, receive, send)


class _ReplayPages:
    def __init__(self, reader: InvestigationReader | None) -> None:
        self._reader = reader
        self._kept = _KeptPages()
        # One page at a time, because the machine has 256 MB. It also means that people
        # who open the same new link at once cause one read, not one each.
        self._turn = anyio.Lock()
        # Of its own, so that pages never take a thread that a tool call is waiting for.
        self._thread = anyio.CapacityLimiter(1)

    async def nothing(self, _request: Request) -> _Page:
        return _NOTHING_HERE

    async def newest(self, request: Request) -> _Page:
        given = request.query_params.get("page", "1")
        if not _NUMBER.fullmatch(given) or (number := int(given)) > LAST_PAGE:
            return _NOTHING_HERE

        async def make(reader: InvestigationReader) -> _Page:
            investigations, has_older = await reader.newest(number)
            if not investigations and number > 1:
                return _NOTHING_HERE
            return await self._render(
                lambda: _page(
                    _LIST.render(
                        investigations=investigations,
                        number=number,
                        has_older=has_older and number < LAST_PAGE,
                    ),
                    lasts_seconds=LIST_LASTS_SECONDS,
                )
            )

        return await self._kept_or(f"list {number}", make)

    async def investigation(self, request: Request) -> _Page:
        wanted = request.path_params["investigation_id"]
        if not _UUID.fullmatch(wanted):
            return _NOTHING_HERE

        async def make(reader: InvestigationReader) -> _Page:
            stored = await reader.investigation(UUID(wanted))
            if stored is None:
                return _NOTHING_HERE
            return await self._render(
                lambda: _page(
                    _DETAIL.render(view=replay_view.replay_view(stored), stored=stored),
                    lasts_seconds=INVESTIGATION_LASTS_SECONDS,
                )
            )

        return await self._kept_or(wanted, make)

    async def tool_call(self, request: Request) -> _Page:
        """One tool call in full, as plain text, which no browser takes for a page."""
        wanted = request.path_params["investigation_id"]
        position = request.path_params["position"]
        if not _UUID.fullmatch(wanted) or not _NUMBER.fullmatch(position):
            return _NOTHING_HERE

        async def make(reader: InvestigationReader) -> _Page:
            text = await reader.tool_call_text(UUID(wanted), int(position))
            if text is None:
                return _NOTHING_HERE
            return await self._render(
                lambda: _page(
                    text, media_type="text/plain", lasts_seconds=INVESTIGATION_LASTS_SECONDS
                )
            )

        return await self._kept_or(f"{wanted} {position}", make)

    async def _render(self, make: Callable[[], _Page]) -> _Page:
        # A large page takes a noticeable part of a second, and tool calls go on meanwhile.
        return await anyio.to_thread.run_sync(make, limiter=self._thread)

    async def _kept_or(
        self, key: str, make: Callable[[InvestigationReader], Awaitable[_Page]]
    ) -> _Page:
        """The page kept under `key`, or else a new one."""
        if self._reader is None:
            return _NO_STORAGE
        if (kept := self._kept.get(key)) is not None:
            return kept
        try:
            with anyio.fail_after(PAGE_TIMEOUT_SECONDS):
                async with self._turn:
                    # Somebody else may have made it while this one waited.
                    if (kept := self._kept.get(key)) is None:
                        kept = await make(self._reader)
                        self._kept.keep(key, kept)
                    return kept
        except (psycopg.Error, TimeoutError) as error:
            reason = describe(error) if isinstance(error, psycopg.Error) else "timed out"
            _log.error("storage not available", reason=reason)
            note_refusal("storage not available", error)
            return _NOT_NOW
