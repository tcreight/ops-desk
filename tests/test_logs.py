"""The shared logging: one JSON object per line, whoever wrote it, built from safe parts."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import textwrap
import threading
import traceback
import warnings

import anyio
import jwt
import pytest

from ops_desk import logs
from tests.helpers import log_lines

SECRET = "opaque-value-no-pattern-knows"

log = logs.get_logger("ops_desk.test")
library = logging.getLogger("some_library.client")


def only_line(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = log_lines(captured.err)
    return line


def test_our_lines_have_the_event_the_fields_and_the_scenario(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs.configure("desk", logging.INFO, scenario="base")
    log.info("tool call", tool="list_hosts", outcome="ok", seconds=0.5)
    line = only_line(capsys)
    assert str(line.pop("time")).endswith("+00:00")
    assert line == {
        "level": "info",
        "process": "desk",
        "scenario": "base",
        "logger": "ops_desk.test",
        "event": "tool call",
        "tool": "list_hosts",
        "outcome": "ok",
        "seconds": 0.5,
    }


def test_a_field_nobody_allowed_is_left_out(capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("desk", logging.INFO)
    log.info("request", authorization=SECRET, status=200)
    captured = capsys.readouterr().err
    assert SECRET not in captured
    (line,) = log_lines(captured)
    assert line["status"] == 200
    # So whoever adds a field finds out why it's missing.
    assert line["left_out"] == ["authorization"]


def test_an_event_put_together_at_run_time_is_left_out(capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("desk", logging.INFO)
    log.info(f"calling with {SECRET}")
    assert only_line(capsys)["event"] == "event left out: not fixed text"


def test_a_value_that_is_not_plain_shows_only_its_type(capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("desk", logging.INFO)
    log.info("request", reason={"authorization": SECRET}, path="x" * 5000)
    line = only_line(capsys)
    assert line["reason"] == "dict"
    assert len(str(line["path"])) == 200


@pytest.mark.parametrize("end", ["\n", "\r\n", "\x0b", "\x1b[2K\r", "\x85", "\u2028", "\u202e"])
def test_no_value_can_forge_a_line(end: str, capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("desk", logging.INFO)
    forged = f'x"}}{end}{{"level": "info", "event": "tool call"}}'
    log.info("request", path=forged)
    output = capsys.readouterr().err
    # `splitlines` also splits at the rarer line breaks.
    assert len(output.splitlines()) == 1
    assert output.isascii()
    assert output.rstrip("\n").isprintable()
    assert json.loads(output)["path"] == forged


# --- Libraries ---------------------------------------------------------------------------


def test_a_library_line_has_its_fixed_text_but_not_the_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs.configure("desk", logging.INFO)
    library.warning("Can't use header %r", SECRET, extra={"tool": SECRET})
    captured = capsys.readouterr().err
    assert SECRET not in captured
    (line,) = log_lines(captured)
    assert line["event"] == "Can't use header %r"
    assert str(line["where"]).startswith("tests/test_logs.py:")


@pytest.mark.parametrize(
    "message", [f"token {SECRET}", f"Traceback:\n  {SECRET}\n", {"token": SECRET}]
)
def test_a_library_message_put_together_at_run_time_is_left_out(
    message: object, capsys: pytest.CaptureFixture[str]
) -> None:
    # Starlette hands uvicorn a whole traceback this way when startup fails.
    logs.configure("desk", logging.INFO)
    library.error(message)
    captured = capsys.readouterr().err
    assert SECRET not in captured
    (line,) = log_lines(captured)
    assert line["event"] == "library message"


@pytest.mark.parametrize(
    ("level", "shown"),
    [
        (logging.DEBUG, ["library info", "library warning", "uvicorn info", "ours debug"]),
        (logging.INFO, ["library warning", "uvicorn info"]),
        (logging.WARNING, ["library warning"]),
        (logging.ERROR, []),
    ],
)
def test_library_debug_lines_are_never_logged(
    level: int, shown: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", level)
    # As a library does when asked for debug output, even after `configure`.
    library.setLevel(logging.DEBUG)
    try:
        library.debug("library debug")
        library.info("library info")
        library.warning("library warning")
        logging.getLogger("uvicorn.error").info("uvicorn info")
        log.debug("ours debug")
    finally:
        library.setLevel(logging.NOTSET)
    assert [line["event"] for line in log_lines(capsys.readouterr().err)] == shown


def test_a_library_that_set_up_its_own_output_loses_it(capsys: pytest.CaptureFixture[str]) -> None:
    library.addHandler(logging.StreamHandler(sys.stderr))
    library.propagate = False
    library.setLevel(logging.CRITICAL)
    logs.configure("desk", logging.INFO)
    library.warning("a plain line")
    assert only_line(capsys)["event"] == "a plain line"


# --- Exceptions and warnings --------------------------------------------------------------


def test_an_exception_is_one_line_with_no_text_or_variables(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs.configure("desk", logging.INFO)

    def fail(header: str) -> None:
        try:
            raise ConnectionRefusedError(111, f"can't connect with {header}")
        except ConnectionRefusedError as error:
            raise ExceptionGroup(header, [ValueError(header)]) from error

    try:
        fail(SECRET)
    except ExceptionGroup:
        log.exception("tool call")
    captured = capsys.readouterr().err
    assert SECRET not in captured
    (line,) = log_lines(captured)
    group, cause = line["exception"]
    assert group["type"] == "builtins.ExceptionGroup"
    assert [inner["type"] for (inner,) in group["exceptions"]] == ["builtins.ValueError"]
    assert group["frames"][-1].endswith(" in fail")
    assert (cause["type"], cause["errno"]) == ("builtins.ConnectionRefusedError", "ECONNREFUSED")


def test_an_exception_hidden_by_from_none_is_still_named(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs.configure("desk", logging.INFO)
    try:
        try:
            raise ConnectionRefusedError(111, SECRET)
        except ConnectionRefusedError:
            raise RuntimeError(SECRET) from None
    except RuntimeError as error:
        log.warning("signing keys not fetched", exc_info=error)
    captured = capsys.readouterr().err
    assert SECRET not in captured
    (line,) = log_lines(captured)
    assert [error["type"] for error in line["exception"]] == [
        "builtins.RuntimeError",
        "builtins.ConnectionRefusedError",
    ]


def test_a_traceback_sent_as_text_still_says_what_the_exception_was(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs.configure("desk", logging.INFO)
    try:
        raise RuntimeError(SECRET)
    except RuntimeError:
        library.error(traceback.format_exc())
    captured = capsys.readouterr().err
    assert SECRET not in captured
    (line,) = log_lines(captured)
    assert line["event"] == "library message"
    assert [error["type"] for error in line["exception"]] == ["builtins.RuntimeError"]


def test_an_exception_logged_as_the_message_still_says_what_it_was(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # What uvicorn does when the port is in use.
    logs.configure("desk", logging.INFO)
    library.error(OSError(98, "address already in use"))
    line = only_line(capsys)
    assert line["exception"] == [{"type": "builtins.OSError", "errno": "EADDRINUSE", "frames": []}]


def test_a_warning_is_one_line_without_its_text(capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("desk", logging.INFO)
    warnings.showwarning(UserWarning(SECRET), UserWarning, __file__, 7)
    captured = capsys.readouterr().err
    assert SECRET not in captured
    (line,) = log_lines(captured)
    assert (line["event"], line["error_type"]) == ("python warning", "UserWarning")
    assert line["where"] == "tests/test_logs.py:7"


def test_an_exception_in_a_thread_is_one_line(capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("desk", logging.INFO)
    thread = threading.Thread(target=lambda: int(SECRET))
    thread.start()
    thread.join()
    captured = capsys.readouterr().err
    assert SECRET not in captured
    assert [line["event"] for line in log_lines(captured)] == ["uncaught exception"]


def test_everything_python_itself_prints_is_json_too() -> None:
    # In a process of its own, because pytest has hooks of its own.
    source = f"""
        import asyncio, logging, warnings
        from ops_desk import logs
        logs.configure("oncall", logging.WARNING)
        class Bad:
            def __del__(self): raise ValueError("{SECRET}")
        bad = Bad(); del bad
        warnings.warn("{SECRET}")
        async def forgotten():
            asyncio.get_running_loop().call_soon(int, "{SECRET}")
            await asyncio.sleep(0.01)
        asyncio.run(forgotten())
        raise RuntimeError("{SECRET}")
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)], capture_output=True, text=True, check=False
    )
    assert (result.returncode, result.stdout) == (1, "")
    assert SECRET not in result.stderr
    unraisable, warning, in_the_loop, uncaught = log_lines(result.stderr)
    assert unraisable["exception"][0]["type"] == "builtins.ValueError"
    assert warning["event"] == "python warning"
    assert in_the_loop["logger"] == "asyncio"
    assert (uncaught["level"], uncaught["error_type"]) == ("critical", "RuntimeError")


def test_a_line_that_cannot_be_written_does_not_print_its_values(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    logs.configure("desk", logging.INFO)

    def fail(*_: object) -> None:
        raise ValueError(SECRET)

    monkeypatch.setattr(logs, "_our_parts", fail)
    log.info("request", path=SECRET)
    assert only_line(capsys) == {"level": "error", "event": "a log line could not be written"}


# --- The trace ID ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_trace_id_is_on_every_line_logged_inside(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logs.configure("desk", logging.INFO)
    log.info("before")
    with logs.use_trace_id("4bf92f3577b34da6a3ce929d0e0e4736"):
        log.info("ours")
        library.warning("a library")
        await anyio.to_thread.run_sync(lambda: log.info("a thread"))
        async with anyio.create_task_group() as tasks:

            async def in_a_task() -> None:
                log.info("a task")

            tasks.start_soon(in_a_task)
    log.info("after")
    lines = log_lines(capsys.readouterr().err)
    with_id = {line["event"] for line in lines if "trace_id" in line}
    assert with_id == {"ours", "a library", "a thread", "a task"}
    assert {line.get("trace_id") for line in lines} == {None, "4bf92f3577b34da6a3ce929d0e0e4736"}


# --- The safety net, the level, and not being configured -----------------------------------------


@pytest.mark.parametrize(
    ("leaked", "left"),
    [
        (jwt.encode({"sub": "user_1"}, "k" * 32, algorithm="HS256"), "[masked]"),
        ("sk-ant-" + "api03-not-a-real-key", "[masked]"),
        ("Bearer 0123456789abcdef0123", "[masked]"),
        ("postgresql://desk:hunter2@db.example/desk", "postgresql://[masked]@db.example/desk"),
    ],
)
def test_things_shaped_like_a_secret_are_masked(
    leaked: str, left: str, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.INFO)
    log.info("request", path=f"/x {leaked} y")
    assert only_line(capsys)["path"] == f"/x {left} y"


def test_the_level_option_ignores_case_and_an_empty_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def chosen(*argv: str) -> int:
        parser = argparse.ArgumentParser()
        logs.add_level_option(parser, "SOME_LOG_LEVEL", default="warning")
        return parser.parse_args(argv).log_level

    monkeypatch.setenv("SOME_LOG_LEVEL", "")
    assert chosen() == logging.WARNING
    monkeypatch.setenv("SOME_LOG_LEVEL", "INFO")
    assert chosen() == logging.INFO
    assert chosen("--log-level", "error") == logging.ERROR


def test_without_configure_nothing_goes_to_stdout() -> None:
    # Such as the eval harness, which will run the agent without its CLI.
    source = "from ops_desk import logs; logs.get_logger('ops_desk.x').error('tool call')"
    result = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True, check=True
    )
    assert result.stdout == ""
