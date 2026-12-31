"""tools/desk_smoke.py: the check after a deploy must fail when the Desk is wrong."""

from __future__ import annotations

from collections.abc import AsyncIterator

import anyio
import pytest

from ops_desk.desk.database import Database
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.lab.scenario import BASE_SCENARIO, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from tests.fake_issuer import FakeIssuer
from tests.helpers import running_desk, running_desk_with_auth
from tools import desk_smoke

pytestmark = pytest.mark.anyio


@pytest.fixture
async def desk() -> AsyncIterator[tuple[str, FakeIssuer]]:
    async with running_desk_with_auth(SimulatedLab(load_scenario(BASE_SCENARIO))) as running:
        yield running


async def smoke(monkeypatch: pytest.MonkeyPatch, url: str, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["desk_smoke", url.removesuffix("/mcp"), *argv])
    # It starts its own event loop.
    await anyio.to_thread.run_sync(desk_smoke.main)


async def test_with_auth_it_says_what_it_could_not_check(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    await smoke(monkeypatch, desk[0], "--auth", "required")
    out = capsys.readouterr().out
    assert "refuses callers without a valid token" in out
    assert "list_hosts was not called" in out


async def test_with_a_token_it_calls_list_hosts(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    monkeypatch.setenv("ONCALL_DESK_TOKEN", issuer.token())
    await smoke(monkeypatch, url, "--auth", "required")
    assert "list_hosts matches base" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="did not return the reshaped-rack"):
        await smoke(monkeypatch, url, "--auth", "required", "--scenario", "reshaped-rack")


async def test_an_open_desk_fails_when_auth_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    async with running_desk(SimulatedLab(load_scenario(BASE_SCENARIO))) as url:
        await smoke(monkeypatch, url, "--auth", "off")
        with pytest.raises(SystemExit, match="without a token"):
            await smoke(monkeypatch, url, "--auth", "required")


async def test_a_desk_that_cannot_fetch_the_keys_fails(
    desk: tuple[str, FakeIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, issuer = desk
    issuer.jwks_status = 500
    with pytest.raises(SystemExit, match="with a forged token is 503"):
        await smoke(monkeypatch, url, "--auth", "required")


async def test_an_issuer_without_client_registration_fails(
    desk: tuple[str, FakeIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, issuer = desk
    issuer.registration_open = False
    with pytest.raises(SystemExit, match="Dynamic Client Registration turned off"):
        await smoke(monkeypatch, url, "--auth", "required")


async def test_it_opens_the_replay_pages(
    database: Database, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lab = SimulatedLab(load_scenario(BASE_SCENARIO))
    async with running_desk(lab) as url:
        await smoke(monkeypatch, url, "--auth", "off")
    assert "open to everyone, and has no database" in capsys.readouterr().out
    async with running_desk(lab, store=InvestigationStore(database, "base")) as url:
        await smoke(monkeypatch, url, "--auth", "off")
    assert "open to everyone, and shows Investigations" in capsys.readouterr().out
    down = InvestigationStore(Database("postgresql://127.0.0.1:1/desk"), "base")
    async with running_desk(lab, store=down) as url:
        with pytest.raises(SystemExit, match="/replay answered 503"):
            await smoke(monkeypatch, url, "--auth", "off")
