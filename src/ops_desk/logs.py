"""JSON logs for both commands: one object per line, on stderr, with no secrets.

Both the Desk and the On-call agent use this module, so it must never import
either of them, or the Lab (ADR-0004).

What keeps secrets out is that a line is built only from parts known to be safe:

- **Our own lines** have a fixed event name and the fields in `FIELDS`. Any other
  field is left out.
- **Library lines** have the message as it stands in the library's source code.
  The values that belong in it are left out, because they can be anything: URLs,
  headers, whole requests. So is a message that the library put together itself.
- **Exceptions** have their type and where they were raised. Their text is left
  out, because it often quotes the input: a header, a token, a connection string.

`_mask` then looks for things shaped like a secret. That is only a safety net: it
can't recognise an API key or a refresh token of a kind it doesn't know.
"""

from __future__ import annotations

import argparse
import errno
import json
import linecache
import logging
import os
import re
import sys
import threading
import traceback
import warnings
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import structlog
from structlog.stdlib import BoundLogger, ProcessorFormatter

if TYPE_CHECKING:
    from structlog.typing import EventDict, WrappedLogger

# Every field our own lines may have. Before adding one, make sure that no caller,
# model or library can put a secret or somebody's text in it.
FIELDS = frozenset(
    {
        # Both
        "tool",
        "outcome",
        "seconds",
        "error_type",
        "reason",
        "where",
        # The Desk
        "method",
        "path",
        "status",
        "host",
        "port",
        "auth",
        "allowed_users",
        "storage",
        "tracing",
        # The On-call agent
        "model",
        "tool_calls",
        "input_tokens",
        "output_tokens",
        "cost_usd",
    }
)

LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}

_EVENT = re.compile(r"[a-z][a-z ]{0,60}")
_LONGEST_VALUE = 200
# The event of a library line whose message was put together at run time.
_LEFT_OUT = "library message"
_MOST_FRAMES = 20
_MOST_EXCEPTIONS = 8

_SECRET_SHAPES = re.compile(
    r"eyJ[\w-]+\.[\w-]+(\.[\w-]*)?"  # a JWT, such as an access token
    r"|sk-ant-[\w-]+"  # an Anthropic API key
    r"|(?i:bearer) [^\s\"\\]{16,}"
    r"|(?<=://)[^/\s\"\\@]+(?=@)"  # the user and password in a URL
)

_trace_id: ContextVar[str | None] = ContextVar("trace_id", default=None)


# --- For the rest of the code ---------------------------------------------------------


def get_logger(name: str) -> BoundLogger:
    """A structlog logger. The event is a few lowercase words; the rest goes in `FIELDS`.

    It doesn't use structlog's global configuration, whose default prints to
    stdout. The On-call agent's stdout is for the Finding, even when something
    other than its CLI runs it.
    """
    logger: BoundLogger = structlog.wrap_logger(
        logging.getLogger(name),
        processors=[structlog.stdlib.filter_by_level, ProcessorFormatter.wrap_for_formatter],
        wrapper_class=BoundLogger,
        context_class=dict,
    )
    return logger


@contextmanager
def use_trace_id(trace_id: str, *, and_after_a_crash: bool = False) -> Generator[None]:
    """Put `trace_id` on every line logged inside, libraries' lines included.

    This is the one place that sets it. Tasks and worker threads started inside get
    it too. With `and_after_a_crash`, an exception leaves it set, for whoever logs
    that exception further out. Only for a task that ends right after.
    """
    token = _trace_id.set(trace_id)
    try:
        yield
    except BaseException:
        if not and_after_a_crash:
            _trace_id.reset(token)
        raise
    _trace_id.reset(token)


def add_level_option(parser: argparse.ArgumentParser, variable: str, default: str) -> None:
    """Add `--log-level`, with the environment variable `variable` behind it."""

    def level(text: str) -> int:
        if text.lower() not in LEVELS:
            raise argparse.ArgumentTypeError(f"must be one of: {', '.join(LEVELS)}")
        return LEVELS[text.lower()]

    parser.add_argument(
        "--log-level",
        type=level,
        # argparse passes a default that is a string through `type` too.
        default=os.environ.get(variable) or default,
        help=f"least serious log lines to write to stderr: {', '.join(LEVELS)}"
        f" (default: ${variable}, else {default})",
    )


def configure(process: str, level: int, *, scenario: str | None = None) -> None:
    """Send everything this process logs to stderr as JSON. Call it once, at the start.

    It takes over whatever logging the libraries set up when they were imported,
    including what `ANTHROPIC_LOG` does. `scenario` goes on every line. Only the
    Desk knows it, and the name can give away the Fault.
    """
    handler = _StderrHandler()
    handler.addFilter(_Wanted(level))
    every_line = {"process": process} | ({"scenario": scenario} if scenario else {})
    handler.setFormatter(
        ProcessorFormatter(
            processors=[
                _Line(every_line),
                structlog.processors.JSONRenderer(),
                # Looked up on each call, so that a test can take it away.
                lambda _logger, _method, line: _mask(cast(str, line)),
            ],
            use_get_message=False,
        )
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for logger in list(root.manager.loggerDict.values()):
        if isinstance(logger, logging.Logger):
            logger.handlers.clear()
            logger.propagate = True
            # `_Wanted` decides, so no library can hide its own warnings.
            logger.setLevel(logging.NOTSET)
    _take_over_what_python_prints()


# --- Which lines, and where to ------------------------------------------------------------


class _Wanted(logging.Filter):
    """Drops library lines that are routine, and always their debug lines.

    A filter on the handler, because a library can set its loggers' levels at any
    time. Their debug lines hold whole requests. The fields of ours never do.
    """

    def __init__(self, level: int) -> None:
        super().__init__()
        self._level = level

    def filter(self, record: logging.LogRecord) -> bool:
        match record.name.partition(".")[0]:
            case "ops_desk":
                least = self._level
            case "uvicorn":
                # Says that the Desk started and stopped.
                least = max(self._level, logging.INFO)
            case _:
                routine = self._level <= logging.DEBUG
                least = logging.INFO if routine else max(self._level, logging.WARNING)
        return record.levelno >= least


class _StderrHandler(logging.Handler):
    """Writes to whatever `sys.stderr` is at the time, one line per record."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
        except Exception:
            # `logging` would print the record's values and a traceback instead.
            line = json.dumps({"level": "error", "event": "a log line could not be written"})
        try:
            sys.stderr.write(f"{line}\n")
            sys.stderr.flush()
        except OSError, ValueError, AttributeError:
            # stderr is closed or missing, so there is nowhere to say so.
            pass


def _take_over_what_python_prints() -> None:
    """Python prints warnings and uncaught exceptions itself, as plain text."""
    log = get_logger("ops_desk.python")

    def show_warning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: object = None,
        line: str | None = None,
    ) -> None:
        # Without its text: pydantic's, for one, quotes the value it is about.
        log.warning(
            "python warning", error_type=category.__name__, where=f"{_short(filename)}:{lineno}"
        )

    def uncaught(
        kind: type[BaseException], error: BaseException | None, trace: object = None
    ) -> None:
        log.critical("uncaught exception", error_type=kind.__name__, exc_info=error)

    def uncaught_in_thread(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not SystemExit:
            uncaught(args.exc_type, args.exc_value)

    def unraisable(args: Any) -> None:
        # Such as an exception in `__del__`.
        uncaught(args.exc_type, args.exc_value)

    warnings.showwarning = show_warning
    sys.excepthook = uncaught
    threading.excepthook = uncaught_in_thread
    sys.unraisablehook = unraisable


# --- What a line holds ----------------------------------------------------------------------


class _Line:
    """The structlog processor that builds each line, from safe parts only."""

    def __init__(self, every_line: Mapping[str, str]) -> None:
        self._every_line = every_line

    def __call__(self, _logger: WrappedLogger, _method: str, given: EventDict) -> EventDict:
        record = cast(logging.LogRecord, given["_record"])
        line: EventDict = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            **self._every_line,
            "logger": record.name,
        }
        if (trace_id := _trace_id.get()) is not None:
            line["trace_id"] = _safe_value(trace_id)
        line |= _our_parts(given) if given["_from_structlog"] else _library_parts(record)
        error = _exception_in(given)
        if error is None and line["event"] == _LEFT_OUT:
            # Often a traceback made into text, as when the Desk fails to start.
            # The exception is then still being handled.
            error = sys.exc_info()[1]
        if error is not None:
            line["exception"] = _describe(error)
        return line


def _our_parts(given: EventDict) -> dict[str, object]:
    event = given["event"]
    # Text put together at run time doesn't look like this, so a value that
    # slipped into the event doesn't get out.
    is_fixed = isinstance(event, str) and _EVENT.fullmatch(event)
    parts: dict[str, object] = {"event": event if is_fixed else "event left out: not fixed text"}
    parts |= {name: _safe_value(value) for name, value in given.items() if name in FIELDS}
    known = FIELDS | {"event", "exc_info", "_record", "_from_structlog"}
    if left_out := sorted(name for name in given if name not in known):
        # The names are from our own source. Says why a new field doesn't show up.
        parts["left_out"] = left_out
    return parts


def _safe_value(value: object) -> object:
    if value is None or isinstance(value, bool | int | float):
        return value
    # JSON escapes line breaks, control characters and everything outside ASCII,
    # so no value can end the line or start another.
    return value[:_LONGEST_VALUE] if isinstance(value, str) else type(value).__name__


def _library_parts(record: logging.LogRecord) -> dict[str, object]:
    message: object = record.msg
    fixed = isinstance(message, str) and _is_in_source(message, record.pathname)
    return {
        "event": message if fixed else _LEFT_OUT,
        # Where to read what the message says.
        "where": f"{_short(record.pathname)}:{record.lineno}",
    }


def _is_in_source(text: str, path: str) -> bool:
    """Whether `text` is written out in that source file, so holds nothing from a run.

    An f-string or a traceback passed as a message isn't. Nor is text split over
    several lines, which is a loss, but not a leak.
    """
    quoted = (json.dumps(text, ensure_ascii=False), repr(text))
    return any(form in line for line in linecache.getlines(path) for form in quoted)


def _short(path: str) -> str:
    """The path as Python imports it. The rest says whose machine this is."""
    roots = [root for root in sys.path if root and path.startswith(f"{root}{os.sep}")]
    return path[len(max(roots, key=len)) + 1 :] if roots else os.path.basename(path)


def _exception_in(given: EventDict) -> BaseException | None:
    match given.get("exc_info") or given["_record"].exc_info:
        case BaseException() as error:
            return error
        case (_, BaseException() as error, _):
            return error
        case True:
            return sys.exc_info()[1]
        case _:
            # uvicorn logs a port that is in use with the exception as the message.
            message = given["_record"].msg
            return message if isinstance(message, BaseException) else None


def _describe(error: BaseException | None, depth: int = 0) -> list[dict[str, object]]:
    """An exception and what caused it: types and places, never text or variables."""
    chain: list[dict[str, object]] = []
    while error is not None and len(chain) < _MOST_EXCEPTIONS:
        kind = type(error)
        described: dict[str, object] = {"type": f"{kind.__module__}.{kind.__qualname__}"}
        if isinstance(error, OSError) and (code := errno.errorcode.get(error.errno or 0)):
            # The operating system's name for it, such as EADDRINUSE.
            described["errno"] = code
        described["frames"] = [
            f"{_short(frame.f_code.co_filename)}:{lineno} in {frame.f_code.co_name}"
            for frame, lineno in traceback.walk_tb(error.__traceback__)
        ][-_MOST_FRAMES:]
        if isinstance(error, BaseExceptionGroup) and depth < _MOST_EXCEPTIONS:
            group = cast("BaseExceptionGroup[BaseException]", error)
            described["exceptions"] = [
                _describe(inner, depth + 1) for inner in group.exceptions[:_MOST_EXCEPTIONS]
            ]
        chain.append(described)
        # Also where `raise ... from None` hides it. The HTTP library does that, and
        # what it hides is whether a connection was refused, or DNS or TLS failed.
        error = error.__cause__ or error.__context__
    return chain


def _mask(line: str) -> str:
    """The safety net. Leaves valid JSON, because no shape includes a quote or a backslash."""
    return _SECRET_SHAPES.sub("[masked]", line)
