"""Where the Desk's database is, and that nothing ever shows its password."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from psycopg.conninfo import conninfo_to_dict

from ops_desk.desk.__main__ import main
from ops_desk.desk.database import (
    DATABASE_VARIABLE,
    Database,
    DatabaseSettingsError,
    database_from,
)
from tests import throwaway_postgres
from tests.throwaway_postgres import SERVER_VARIABLE, THROWAWAY_NAME, throwaway_server

# The shape of the string Neon's dashboard gives out.
REMOTE = "postgresql://owner:hidden-word@db.example/desk?sslmode=require&channel_binding=require"


def test_no_database_is_not_an_error() -> None:
    assert database_from({}) is None
    assert database_from({DATABASE_VARIABLE: "  \n"}) is None


@pytest.mark.parametrize("weaker", ["require", "disable", "prefer", "verify-ca"])
def test_a_remote_server_always_has_to_prove_who_it_is(weaker: str) -> None:
    database = database_from(
        {DATABASE_VARIABLE: REMOTE.replace("sslmode=require", f"sslmode={weaker}")}
    )
    assert database is not None
    settings = conninfo_to_dict(database.conninfo)
    assert settings["sslmode"] == "verify-full"
    assert str(settings["sslrootcert"]).endswith("cacert.pem")
    assert settings["channel_binding"] == "require"
    assert settings["password"] == "hidden-word"


@pytest.mark.parametrize(
    ("where", "needs_tls"),
    [
        ("host=127.0.0.1", False),
        ("host=localhost", False),
        ("host=/tmp", False),
        ("host=localhost,db.example", True),
        # libpq connects to hostaddr, whatever host says.
        ("host=localhost hostaddr=203.0.113.9", True),
        ("host=localhost.db.example", True),
    ],
)
def test_only_this_machine_may_go_without_tls(where: str, needs_tls: bool) -> None:
    database = database_from({DATABASE_VARIABLE: f"{where} dbname=desk"})
    assert database is not None
    assert (conninfo_to_dict(database.conninfo).get("sslmode") == "verify-full") is needs_tls


def test_the_repr_does_not_show_the_connection_string() -> None:
    database = database_from({DATABASE_VARIABLE: REMOTE})
    assert "hidden-word" not in repr(database)
    assert "db.example" not in repr(database)


@pytest.mark.parametrize(
    "value",
    [
        "postgres owner:hidden-word",
        "postgresql://owner:hidden-word@db.example",
        "postgresql://owner:hidden-word@/desk",
        "https://owner:hidden-word@db.example/desk",
        "postgresql://owner:hidden-word@db.example:port/desk?x=%zz",
    ],
)
@pytest.mark.parametrize("arguments", [[], ["--check"]])
def test_a_string_that_cannot_work_stops_the_desk_without_quoting_it(
    value: str,
    arguments: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(DatabaseSettingsError) as refused:
        database_from({DATABASE_VARIABLE: value})
    # `raise ... from None` hides the cause, and hides it from a traceback too.
    assert refused.value.__suppress_context__ or refused.value.__context__ is None
    monkeypatch.setenv(DATABASE_VARIABLE, value)
    with pytest.raises(SystemExit) as raised:
        main(arguments)
    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert DATABASE_VARIABLE in captured.err
    assert "hidden" not in captured.out + captured.err


def test_checking_the_settings_does_not_connect(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(self: Database) -> None:
        raise AssertionError("connected")

    monkeypatch.setattr(Database, "connect", refuse)
    monkeypatch.setattr(Database, "connect_async", refuse)
    monkeypatch.setenv(DATABASE_VARIABLE, REMOTE)
    main(["--check"])
    error = capsys.readouterr().err
    # On this machine without auth, as with a plain `uv run desk`.
    assert (
        "storage: OFF. This Desk doesn't store Investigations, because it runs without auth"
        in error
    )
    assert "hidden" not in error


# --- The tests' own safeguard --------------------------------------------------------


@pytest.mark.parametrize(
    "server",
    [
        REMOTE,
        f"postgresql://owner:hidden-word@db.example/{THROWAWAY_NAME}",
        "postgresql://owner:hidden-word@127.0.0.1/desk",
        f"host=127.0.0.1 hostaddr=203.0.113.9 dbname={THROWAWAY_NAME}",
        "host=127.0.0.1",
    ],
)
def test_the_tests_refuse_a_database_that_may_be_real(server: str) -> None:
    with pytest.raises(pytest.UsageError) as refused, throwaway_server({SERVER_VARIABLE: server}):
        pass
    assert "hidden" not in str(refused.value)


def test_in_ci_a_missing_database_is_a_failure_and_not_a_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bundled() -> Generator[str]:
        raise AssertionError("started its own")

    monkeypatch.setattr(throwaway_postgres, "_bundled_server", bundled)
    with (
        pytest.raises(pytest.fail.Exception, match="never skipped"),
        throwaway_server({"CI": "true"}),
    ):
        pass
