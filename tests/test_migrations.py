"""`desk --migrate`: safe to run again, at the same time, and with nothing to do."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import psycopg
import pytest

from ops_desk.desk.__main__ import main
from ops_desk.desk.database import DATABASE_VARIABLE, Database
from ops_desk.desk.migrate import Migration, MigrationError, migrate, packaged_migrations


def tables(database: Database) -> set[str]:
    with database.connect() as connection:
        rows = connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        ).fetchall()
    return {row[0] for row in rows}


def test_the_versions_are_1_2_3_without_a_gap() -> None:
    versions = [migration.version for migration in packaged_migrations()]
    assert versions == list(range(1, len(versions) + 1))
    assert versions


def test_running_it_again_does_nothing(empty_database: Database) -> None:
    assert migrate(empty_database) == packaged_migrations()
    assert tables(empty_database) == {
        "schema_migrations",
        "investigations",
        "tool_calls",
        "remarks",
    }
    assert migrate(empty_database) == ()


def test_two_runs_at_once_apply_everything_once(empty_database: Database) -> None:
    runs = 4
    together = Barrier(runs)

    def run(_: int) -> int:
        together.wait()
        return len(migrate(empty_database))

    with ThreadPoolExecutor(runs) as pool:
        applied = sorted(pool.map(run, range(runs)))
    assert applied == [0, 0, 0, len(packaged_migrations())]


def test_a_migration_that_fails_changes_nothing(empty_database: Database) -> None:
    good = Migration(1, "0001_good.sql", b"CREATE TABLE good (id integer)")
    bad = Migration(
        2, "0002_bad.sql", b"CREATE TABLE bad (id integer); CREATE TABLE good (id text)"
    )
    with pytest.raises(MigrationError, match='0002_bad.sql failed: relation "good" already exists'):
        migrate(empty_database, [good, bad])
    assert tables(empty_database) == set()


def test_only_what_is_missing_is_applied(empty_database: Database) -> None:
    first = Migration(1, "0001_first.sql", b"CREATE TABLE first (id integer)")
    second = Migration(2, "0002_second.sql", b"CREATE TABLE second (id integer)")
    assert migrate(empty_database, [first]) == (first,)
    assert migrate(empty_database, [first, second]) == (second,)
    # An older Desk deployed again knows only the first.
    assert migrate(empty_database, [first]) == ()


def test_an_applied_migration_may_not_be_edited(empty_database: Database) -> None:
    migrate(empty_database, [Migration(1, "0001_a.sql", b"CREATE TABLE a (id integer)")])
    edited = Migration(1, "0001_a.sql", b"CREATE TABLE a (id bigint)")
    with pytest.raises(MigrationError, match="0001_a.sql has changed since it was applied"):
        migrate(empty_database, [edited])


# --- The command Fly runs before each deploy ---------------------------------------


def test_the_command_migrates(
    empty_database: Database, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(DATABASE_VARIABLE, empty_database.conninfo)
    # Like the image, which listens on every address, and with no auth settings.
    main(["--host", "0.0.0.0", "--port", "8000", "--migrate"])
    assert "migrate: 0001_investigations.sql" in capsys.readouterr().err
    main(["--migrate"])
    assert "migrate: nothing to do" in capsys.readouterr().err


def test_without_a_database_the_command_succeeds(capsys: pytest.CaptureFixture[str]) -> None:
    # Or a merge before Neon is set up would stop every deploy.
    main(["--host", "0.0.0.0", "--migrate"])
    assert f"{DATABASE_VARIABLE} is not set, so there is nothing to do" in capsys.readouterr().err


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://someone:hidden-word@127.0.0.1:1/desk",
        "postgresql://someone:hidden-word@desk.invalid/desk",
        "postgresql://someone:hidden-word@/desk?wrong=1",
        "someone hidden-word",
    ],
)
def test_a_database_that_cannot_be_used_fails_without_quoting_it(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(DATABASE_VARIABLE, url)
    with pytest.raises(SystemExit) as raised:
        main(["--migrate"])
    assert raised.value.code == 1
    error = capsys.readouterr().err
    assert re.match("migrate: .+", error)
    assert not re.search("hidden|someone|invalid/", error)


def test_the_check_constraint_refuses_an_investigation_that_ends_both_ways(
    database: Database,
) -> None:
    with database.connect() as connection, pytest.raises(psycopg.errors.CheckViolation):
        connection.execute(
            "INSERT INTO investigations (reported_by, report_id, report_sha256, scenario,"
            " incident_id, incident_summary, incident_fired_at, model, max_tool_calls,"
            " uncached_input_tokens, cache_write_tokens, cache_read_tokens, output_tokens,"
            " wall_seconds, diagnosis, evidence, recommended_actions, failure)"
            " VALUES ('u', gen_random_uuid(), '', 's', 'i', 's', now(), 'm', 1, 0, 0, 0, 0, 0,"
            " 'both', '{}', '{}', 'both')"
        )
