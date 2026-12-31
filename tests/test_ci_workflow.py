"""The parts of the CI workflow that decide what may deploy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOW = Path(__file__).parent.parent / ".github" / "workflows" / "ci.yml"


@pytest.fixture
def workflow() -> dict[Any, Any]:
    return yaml.safe_load(WORKFLOW.read_text())


def test_deploy_waits_for_every_other_job(workflow: dict[Any, Any]) -> None:
    jobs = workflow["jobs"]
    assert set(jobs["deploy"]["needs"]) == set(jobs) - {"deploy"}


def test_every_gate_runs_whatever_started_the_workflow(workflow: dict[Any, Any]) -> None:
    # A job skipped by its own `if` would let a run by hand past it.
    conditional = [name for name, job in workflow["jobs"].items() if "if" in job]
    assert conditional == ["deploy"]


def test_only_main_deploys_by_a_merge_or_by_hand(workflow: dict[Any, Any]) -> None:
    # YAML reads the key `on` as true.
    assert set(workflow[True]) == {"pull_request", "push", "workflow_dispatch"}
    assert " ".join(workflow["jobs"]["deploy"]["if"].split()) == (
        "(github.event_name == 'push' || github.event_name == 'workflow_dispatch')"
        " && github.ref == 'refs/heads/main' && vars.FLY_APP != ''"
    )
