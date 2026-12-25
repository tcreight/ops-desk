"""`uv run scenario render <file>`: prints a Scenario's generated state."""

from __future__ import annotations

import json
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from ops_desk.lab.cli import main
from ops_desk.lab.scenario import BASE_SCENARIO


def test_scenario_is_an_installed_command() -> None:
    (script,) = entry_points(group="console_scripts", name="scenario")
    assert script.value == "ops_desk.lab.cli:main"


def test_render_prints_the_generated_state(capsys: pytest.CaptureFixture[str]) -> None:
    main(["render", str(BASE_SCENARIO)])
    out = capsys.readouterr().out
    assert json.loads(out)["scenario"]["name"] == "base"


def test_a_bad_file_prints_the_field_and_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\nseed: one\nlab_clock: 2026-12-01T03:00:00Z\n")
    with pytest.raises(SystemExit) as raised:
        main(["render", str(bad)])
    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{bad}: seed: Input should be a valid integer" in captured.err
    assert "Traceback" not in captured.err


def test_a_subcommand_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 2
