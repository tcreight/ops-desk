"""The parts of the CI workflow that decide what may deploy."""

from __future__ import annotations

import json
import re
import shlex
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from ops_desk.desk.__main__ import parse_args
from tests.throwaway_postgres import SERVER_VARIABLE, refuse_unless_throwaway

ROOT = Path(__file__).parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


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


def test_the_database_tests_have_a_throwaway_database(workflow: dict[Any, Any]) -> None:
    job = workflow["jobs"]["checks"]
    assert "postgres" in job["services"]
    (tests,) = [step for step in job["steps"] if step.get("name") == "Tests"]
    refuse_unless_throwaway(tests["env"][SERVER_VARIABLE])


def test_fly_migrates_with_the_images_own_command() -> None:
    # Fly runs the entrypoint with the release command after it.
    fly = tomllib.loads((ROOT / "fly.toml").read_text())
    entrypoint = re.search(r"^ENTRYPOINT (.+)$", (ROOT / "Dockerfile").read_text(), re.MULTILINE)
    assert entrypoint
    program, *arguments = json.loads(entrypoint[1])
    assert program == "desk"
    # No auth settings here, and none needed.
    assert parse_args([*arguments, *shlex.split(fly["deploy"]["release_command"])]).migrate


def test_only_the_steps_that_need_the_real_connection_string_have_it(
    workflow: dict[Any, Any],
) -> None:
    secret = "secrets.DESK_DATABASE_URL"
    jobs = workflow["jobs"]
    assert [name for name, job in jobs.items() if secret in json.dumps(job)] == ["deploy"]
    deploy = jobs["deploy"]
    holders = [step for step in deploy["steps"] if secret in json.dumps(step)]
    assert [step["name"] for step in holders] == ["Check the settings", "Give Fly the database"]
    for step in holders:
        # Through the environment, never written into the script itself.
        assert secret not in step["run"]
    assert secret not in json.dumps(deploy["env"])
    assert "--env DESK_DATABASE_URL" not in json.dumps(deploy["steps"])
