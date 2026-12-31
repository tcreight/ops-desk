"""The public replay pages: `GET /replay` and what is under it.

Anybody may read them, without a login, and nobody can change anything through them.
They only read, and Postgres enforces that (`investigation_reader.py`).

Two things are shared with the MCP tools and must not be used up here: a machine with
256 MB, and a database that sleeps when nobody needs it. So:

- One page is made at a time, off the event loop, from a limited amount of data, and is
  kept for a while afterwards. Few others may wait for their turn.
- An address that leads nowhere never gets a turn. The pages know which there are.
- Only so many large pages are sent at once, and slow readers are dropped (also in
  `slow_readers.py`).
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import re
import time
import zlib
from collections import Counter, OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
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
from ops_desk.desk.investigation_reader import MOST_LISTED, PAGE_SIZE, InvestigationReader
from ops_desk.desk.request_log import note_path, note_refusal
from ops_desk.logs import get_logger

_log = get_logger(__name__)

LIST_PATH = "/replay"
DETAIL_PATH = "/replay/{investigation_id}"
TOOL_CALL_PATH = "/replay/{investigation_id}/tool-calls/{position}"
_ANYTHING_ELSE = "/replay/{rest:path}"

# For waiting for a page's turn, and for each read. A read that has started is finished
# even if its visitor's time is up. Neon usually wakes in under a second.
PAGE_TIMEOUT_SECONDS = 9
# How long a page is used before it is read again, here and in browsers. The list
# changes when an Investigation is stored. An Investigation never does, unless the
# maintainer deletes it.
LIST_LASTS_SECONDS = 60
INVESTIGATION_LASTS_SECONDS = 600
# After that, an old page is better than none for this long. It is what visitors get while
# one of them waits for the new one, or if there can't be one now.
STALE_SECONDS = 600
REFRESH_TIMEOUT_SECONDS = 2
# Compressed. A usual page is about 10 kB, and the largest possible well under 1 MB.
MOST_BYTES_KEPT = 8 * 1024 * 1024
# The least time between two looks at which Investigations there are.
INDEX_EVERY_SECONDS = 1
# How many different pages may wait for their turn. The start of the list always may.
MOST_WAITING = 8
_START = "list 1"

# Pages above this size, as sent, are large. Compressed, few real ones are.
LARGE_BYTES = 32 * 1024
MOST_LARGE_AT_ONCE = 16
# For a whole page. `slow_readers.py` has the limit for each piece.
SEND_TIMEOUT_SECONDS = 60
PIECE_BYTES = 16 * 1024
LAST_PAGE = MOST_LISTED // PAGE_SIZE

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
cast(dict[str, Any], _templates.tests).update(scripted=replay_view.is_scripted)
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


async def _pieces(page: _Page, is_compressed: bool) -> AsyncGenerator[bytes]:
    """The page, each piece made when the visitor has taken the one before.

    A whole copy for each slow visitor would fill the machine's memory: a few kB can
    unpack to megabytes.
    """
    if is_compressed:
        for start in range(0, len(page.compressed), PIECE_BYTES):
            yield page.compressed[start : start + PIECE_BYTES]
        return
    unpacker = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)  # 16 means gzip.
    rest = page.compressed
    while piece := unpacker.decompress(rest, PIECE_BYTES):
        yield piece
        rest = unpacker.unconsumed_tail


_QUALITY = re.compile(r"q=([01](?:\.[0-9]{0,3})?)")


def _takes_gzip(accept_encoding: str) -> bool:
    """Whether the visitor's `Accept-Encoding` allows gzip. `q=0` means "not this"."""
    qualities: dict[str, float] = {}
    for item in accept_encoding.lower().split(","):
        coding, _, parameter = item.partition(";")
        quality = _QUALITY.fullmatch(parameter.strip() or "q=1")
        qualities[coding.strip()] = float(quality[1]) if quality else 0
    return qualities.get("gzip", qualities.get("*", 0)) > 0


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
_TOO_BUSY = _message(
    503,
    "Too many visitors",
    "Too many people are reading these pages right now. It should pass in a moment.",
    try_again=True,
)
_BROKEN = _message(
    500, "This page can’t be shown", "Something went wrong while making it. The error is logged."
)


class _KeptPages:
    """The last pages made, so that a link many people open is read from Postgres once."""

    def __init__(self) -> None:
        self._pages: OrderedDict[str, tuple[float, _Page]] = OrderedDict()
        self._bytes = 0

    def get(self, key: str, *, or_stale: bool = False) -> _Page | None:
        until, page = self._pages.get(key, (0.0, None))
        if page is None or time.monotonic() >= until + (STALE_SECONDS if or_stale else 0):
            return None
        self._pages.move_to_end(key)
        return page

    def keep(self, key: str, page: _Page) -> None:
        """Instead of any there is. A page for one request only isn't kept."""
        if key in self._pages:
            self._bytes -= len(self._pages.pop(key)[1].compressed)
        if not page.lasts_seconds:
            return
        self._pages[key] = (time.monotonic() + page.lasts_seconds, page)
        self._bytes += len(page.compressed)
        while self._bytes > MOST_BYTES_KEPT:
            self._bytes -= len(self._pages.popitem(last=False)[1][1].compressed)


def replay_routes(reader: InvestigationReader | None) -> list[Route]:
    """Every route of the pages. `reader` is None on a Desk without a database."""
    pages = _ReplayPages(reader)
    return [
        # In this order: the last one matches everything.
        Route(path, _ReadOnly(path, answer, pages))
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

    def __init__(
        self, path: str, answer: Callable[[Request], Awaitable[_Page]], pages: _ReplayPages
    ) -> None:
        self._path = path
        self._answer = answer
        self._pages = pages

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The log gets the kind of page. Which one somebody looked at is their business.
        note_path(self._path)
        request = Request(scope, receive)
        page = await self._page(request)
        is_compressed = _takes_gzip(request.headers.get("Accept-Encoding", ""))
        size = len(page.compressed) if is_compressed else page.size
        if request.method == "HEAD" or size <= LARGE_BYTES:
            await self._send(page, is_compressed, scope, receive, send)
        elif self._pages.large_being_sent >= MOST_LARGE_AT_ONCE:
            note_refusal("too many visitors")
            await self._send(_TOO_BUSY, is_compressed, scope, receive, send)
        else:
            self._pages.large_being_sent += 1
            try:
                await self._send(page, is_compressed, scope, receive, send)
            finally:
                self._pages.large_being_sent -= 1

    async def _page(self, request: Request) -> _Page:
        if request.method not in ("GET", "HEAD"):
            return _NOT_ALLOWED
        try:
            return await self._answer(request)
        except Exception as error:
            # Logged without its text, which could quote what was stored (`logs.py`).
            _log.error("replay page failed", exc_info=error)
            return _BROKEN

    async def _send(
        self, page: _Page, is_compressed: bool, scope: Scope, receive: Receive, send: Send
    ) -> None:
        headers = {
            **SECURITY_HEADERS,
            "Cache-Control": f"public, max-age={page.lasts_seconds}"
            if page.lasts_seconds
            else "no-store",
            "Content-Length": str(len(page.compressed) if is_compressed else page.size),
            "Vary": "Accept-Encoding",
        }
        if is_compressed:
            headers["Content-Encoding"] = "gzip"
        if page.status == 405:
            headers["Allow"] = "GET, HEAD"
        if page.status == 503:
            headers["Retry-After"] = "5"
        media_type = f"{page.media_type}; charset=utf-8"
        if scope["method"] == "HEAD":
            response = Response(None, page.status, headers, media_type)
        else:
            pieces = _pieces(page, is_compressed)
            response = StreamingResponse(pieces, page.status, headers, media_type)
        with anyio.move_on_after(SEND_TIMEOUT_SECONDS):
            await response(scope, receive, send)


class _TooBusyError(Exception):
    """Enough other pages are waiting for their turn."""


class _ReplayPages:
    def __init__(self, reader: InvestigationReader | None) -> None:
        self._reader = reader
        self._kept = _KeptPages()
        # One page at a time, because the machine has 256 MB. It also means that people
        # who open the same new link at once cause one read, not one each.
        self._turn = anyio.Lock()
        # The pages that want a turn, and by how many visitors.
        self._waiting: Counter[str] = Counter()
        # Which Investigations there are, with the number of tool calls in each. Read on
        # its own turn, and only for an address that isn't in it.
        self._index: dict[UUID, int] = {}
        self._index_turn = anyio.Lock()
        self._index_read_at = self._index_asked_at = float("-inf")
        # Counted by `_ReadOnly`.
        self.large_being_sent = 0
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

        def exists() -> bool:
            return number == 1 or PAGE_SIZE * (number - 1) < len(self._index)

        return await self._kept_or(f"list {number}", exists, make)

    async def investigation(self, request: Request) -> _Page:
        wanted = request.path_params["investigation_id"]
        if not _UUID.fullmatch(wanted):
            return _NOTHING_HERE
        wanted_id = UUID(wanted)

        async def make(reader: InvestigationReader) -> _Page:
            stored = await reader.investigation(wanted_id)
            if stored is None:
                self._index.pop(wanted_id, None)
                return _NOTHING_HERE
            return await self._render(
                lambda: _page(
                    _DETAIL.render(view=replay_view.replay_view(stored), stored=stored),
                    lasts_seconds=INVESTIGATION_LASTS_SECONDS,
                )
            )

        return await self._kept_or(wanted, lambda: wanted_id in self._index, make)

    async def tool_call(self, request: Request) -> _Page:
        """One tool call in full, as plain text, which no browser takes for a page."""
        wanted = request.path_params["investigation_id"]
        position = request.path_params["position"]
        if not _UUID.fullmatch(wanted) or not _NUMBER.fullmatch(position):
            return _NOTHING_HERE
        wanted_id, number = UUID(wanted), int(position)

        async def make(reader: InvestigationReader) -> _Page:
            text = await reader.tool_call_text(wanted_id, number)
            if text is None:
                self._index.pop(wanted_id, None)
                return _NOTHING_HERE
            return await self._render(
                lambda: _page(
                    text, media_type="text/plain", lasts_seconds=INVESTIGATION_LASTS_SECONDS
                )
            )

        def exists() -> bool:
            return number <= self._index.get(wanted_id, 0)

        return await self._kept_or(f"{wanted} {position}", exists, make)

    async def _render(self, make: Callable[[], _Page]) -> _Page:
        # A large page takes a noticeable part of a second, and tool calls go on meanwhile.
        return await anyio.to_thread.run_sync(make, limiter=self._thread)

    async def _kept_or(
        self,
        key: str,
        exists: Callable[[], bool],
        make: Callable[[InvestigationReader], Awaitable[_Page]],
    ) -> _Page:
        """The page kept under `key`, or else a new one."""
        if self._reader is None:
            return _NO_STORAGE
        if (kept := self._kept.get(key)) is not None:
            return kept
        stale = self._kept.get(key, or_stale=True)
        if stale is not None and key in self._waiting:
            return stale
        try:
            limit = REFRESH_TIMEOUT_SECONDS if stale else PAGE_TIMEOUT_SECONDS
            with anyio.fail_after(limit):
                if not exists():
                    await self._read_index(self._reader)
                    if not exists():
                        return _NOTHING_HERE
                with self._place_for(key):
                    async with self._turn:
                        # Somebody else may have made it while this one waited.
                        if (kept := self._kept.get(key)) is None:
                            # With a limit of its own, as in `_read_index`.
                            with anyio.fail_after(limit, shield=True):
                                kept = await make(self._reader)
                            self._kept.keep(key, kept)
                        return kept
        except _TooBusyError:
            note_refusal("too many visitors")
            return stale or _TOO_BUSY
        except (psycopg.Error, TimeoutError) as error:
            reason = describe(error) if isinstance(error, psycopg.Error) else "timed out"
            _log.error("storage not available", reason=reason)
            note_refusal("storage not available", error)
            return stale or _NOT_NOW

    @contextmanager
    def _place_for(self, key: str) -> Generator[None]:
        """A place among those waiting. Visitors to the same page share one."""
        if key not in self._waiting and key != _START and len(self._waiting) >= MOST_WAITING:
            raise _TooBusyError
        self._waiting[key] += 1
        try:
            yield
        finally:
            self._waiting[key] -= 1
            if not self._waiting[key]:
                del self._waiting[key]

    async def _read_index(self, reader: InvestigationReader) -> None:
        """Learn which Investigations there are, as of now or later.

        However many visitors ask for addresses that lead nowhere, they share one read a
        second, and none of them takes a turn from a page that does exist.
        """
        arrived = time.monotonic()
        async with self._index_turn:
            if self._index_read_at >= arrived:
                return
            too_soon = self._index_asked_at + INDEX_EVERY_SECONDS - time.monotonic()
            await anyio.sleep(max(0, too_soon))
            self._index_asked_at = started = time.monotonic()
            # With a time limit of its own. After an outage, whoever is first in line has
            # hardly any left, and so would the next: every read would be cut short.
            with anyio.fail_after(PAGE_TIMEOUT_SECONDS, shield=True):
                self._index = await reader.index()
            self._index_read_at = started
