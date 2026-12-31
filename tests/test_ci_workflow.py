"""The parts of the CI workflow that decide what may deploy."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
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


@pytest.mark.parametrize("database", ["", "postgresql://desk@db.example/desk"])
@pytest.mark.parametrize("tracing_key", ["", "x-honeycomb-team=a-key"])
def test_the_deploy_gives_fly_whichever_of_storage_and_tracing_is_set(
    database: str, tracing_key: str, workflow: dict[Any, Any], tmp_path: Path
) -> None:
    flyctl = tmp_path / "flyctl"
    flyctl.write_text(f'#!/bin/sh\necho "$*" >> {tmp_path}/arguments\ncat >> {tmp_path}/given\n')
    flyctl.chmod(0o755)
    (tmp_path / "given").touch()
    given = {"DESK_DATABASE_URL": database, "OTEL_EXPORTER_OTLP_HEADERS": tracing_key}
    names = [step.get("name", "") for step in workflow["jobs"]["deploy"]["steps"]]
    gives = [name for name in names if name.startswith("Give Fly")]
    assert len(gives) == 2
    for step in workflow["jobs"]["deploy"]["steps"]:
        if step.get("name") in gives:
            environment = given | {"RUNNER_TEMP": str(tmp_path), "FLY_APP": "an-app"}
            # As GitHub runs them.
            command = ["bash", "-e", "-c", step["run"]]
            subprocess.run(command, env=os.environ | environment, check=True)
    expected = [f"{name}={value}" for name, value in given.items() if value]
    assert sorted((tmp_path / "given").read_text().splitlines()) == sorted(expected)
    if expected:
        arguments = (tmp_path / "arguments").read_text().splitlines()
        # Staged, so that neither deploys by itself before the other is there.
        assert set(arguments) == {"secrets import --stage --app an-app"}
    # The deploy itself comes after both.
    assert max(names.index(name) for name in gives) < names.index("Deploy")


def test_only_the_step_that_gives_fly_the_tracing_key_has_it(workflow: dict[Any, Any]) -> None:
    secret = "secrets.OTEL_EXPORTER_OTLP_HEADERS"
    jobs = workflow["jobs"]
    assert [name for name, job in jobs.items() if secret in json.dumps(job)] == ["deploy"]
    deploy = jobs["deploy"]
    assert secret not in json.dumps(deploy["env"])
    (holder,) = [step for step in deploy["steps"] if secret in json.dumps(step)]
    assert holder["name"] == "Give Fly the tracing key"
    # Through the environment, never written into the script itself.
    assert secret not in holder["run"]
    assert "--env OTEL_EXPORTER_OTLP_HEADERS" not in json.dumps(deploy["steps"])
