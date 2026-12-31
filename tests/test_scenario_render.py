"""`render`: the generated state of a Simulated lab, as stable JSON (ADR-0006)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.resources.abc import Traversable
from pathlib import Path

import pytest

from ops_desk.lab.render import render
from ops_desk.lab.scenario import BASE_SCENARIO, SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab

CHANGED = """\
name: changed
seed: 11
lab_clock: 2026-12-01T03:00:00Z
hosts:
  remove: [gpu-1]
  change:
    pve-2: {memory_gib: 64}
containers:
  remove: [llm, notebooks]
faults:
  - {type: failing-disk, target: pve-3}
incidents:
  - {id: INC-1, summary: pve-2 memory pressure, fired_at: 2026-12-01T02:55:00Z, subject: pve-2}
"""


def render_file(path: Path) -> str:
    return render(SimulatedLab(load_scenario(path)))


@pytest.fixture
def changed(tmp_path: Path) -> Path:
    path = tmp_path / "changed.yaml"
    path.write_text(CHANGED)
    return path


def test_loading_the_same_scenario_twice_renders_identically(changed: Path) -> None:
    # The same file and seed always give the same Lab (ADR-0006).
    assert render_file(changed) == render_file(changed)


def test_render_has_the_scenario_header_and_the_lab(changed: Path) -> None:
    state = json.loads(render_file(changed))
    assert sorted(state) == [
        "containers",
        "faults",
        "gpus",
        "history",
        "hosts",
        "incidents",
        "scenario",
    ]
    assert state["scenario"] == {
        "lab_clock": "2026-12-01T03:00:00Z",
        "name": "changed",
        "seed": 11,
    }
    assert [host["name"] for host in state["hosts"]] == ["pve-1", "pve-2", "pve-3", "nas-1"]
    assert state["incidents"][0]["subject"] == "pve-2"


def test_render_shows_the_gpus() -> None:
    # What get_gpu_status serves: the readings too, not just the hardware.
    lab = SimulatedLab(load_scenario(BASE_SCENARIO))
    (gpu,) = json.loads(render(lab))["gpus"]
    assert gpu == lab.get_gpu_status("gpu-1")[0].model_dump(mode="json")


def test_render_shows_the_generated_state_not_the_file(changed: Path) -> None:
    # The changed field appears in place, on the host it changed.
    pve_2 = json.loads(render_file(changed))["hosts"][1]
    assert pve_2["memory_gib"] == 64
    assert pve_2["fqdn"] == "pve-2.base.example"


def test_render_is_diffable(changed: Path) -> None:
    text = render_file(changed)
    # One value per line, sorted keys and a trailing newline: a change to one
    # field shows up as a one-line diff.
    assert text.endswith("}\n")
    assert '  "containers": [\n' in text
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"


SCENARIO_FILES = sorted(
    (entry for entry in SCENARIOS.iterdir() if entry.name.endswith(".yaml")),
    key=lambda entry: entry.name,
)


def test_at_least_the_base_scenario_is_packaged() -> None:
    assert "base.yaml" in [entry.name for entry in SCENARIO_FILES]


@pytest.mark.parametrize("scenario", SCENARIO_FILES, ids=lambda entry: entry.name)
def test_every_packaged_scenario_matches_its_committed_render(scenario: Traversable) -> None:
    # A generator change can quietly change every Scenario at once, so the
    # rendered state is committed and any change must show up in review
    # (ADR-0006).
    committed = SCENARIOS / scenario.name.replace(".yaml", ".render.json")
    regenerate = (
        f"uv run scenario render src/ops_desk/scenarios/{scenario.name} > "
        f"src/ops_desk/scenarios/{committed.name}"
    )
    assert committed.is_file(), f"no committed render; create it with: {regenerate}"
    assert render(SimulatedLab(load_scenario(scenario))) == committed.read_text(), (
        f"the render changed; review it, then regenerate with: {regenerate}"
    )


def test_a_packaged_scenario_exercises_every_kind_of_change() -> None:
    # base.yaml has no changes, so the golden test needs a second Scenario
    # to pin down adds, removals, changes and moves across processes.
    assert "reshaped-rack.yaml" in [entry.name for entry in SCENARIO_FILES]


def _render_in_a_new_process(path: str, hash_seed: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "ops_desk.lab.cli", "render", path],
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def test_render_does_not_depend_on_hash_randomization(changed: Path) -> None:
    # Rendering twice in one process can't catch an order that comes from a
    # set: both runs share one hash seed. Two processes with different seeds can.
    first = _render_in_a_new_process(str(changed), "1")
    second = _render_in_a_new_process(str(changed), "2")
    assert first == second
    assert first == render_file(changed)


@pytest.mark.parametrize("name", ["throttled-gpu", "false-alarm"])
def test_a_packaged_scenario_renders_the_same_in_every_process(name: str) -> None:
    path = str(SCENARIOS / f"{name}.yaml")
    committed = (SCENARIOS / f"{name}.render.json").read_text()
    assert _render_in_a_new_process(path, "1") == committed
    assert _render_in_a_new_process(path, "2") == committed
