"""ADR-0004: the On-call agent reaches the Lab only over MCP, never by import.

src/ops_desk/oncall/ruff.toml bans `ops_desk.desk` and `ops_desk.lab` inside the
oncall package. These tests feed one-line probes to ruff through stdin with a
pretend filename, so ruff applies the config for that path without a failing
file ever sitting in the tree.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ONCALL_PROBE = "src/ops_desk/oncall/probe.py"


def ruff_check(source: str, filename: str) -> subprocess.CompletedProcess[str]:
    """Run the repo's ruff on `source` as though it lived at `filename`."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--no-cache",
            "--output-format=concise",
            # Only the import rules: a one-line probe would otherwise trip
            # unrelated rules such as F401 (imported but unused).
            "--select=TID",
            "--stdin-filename",
            filename,
            "-",
        ],
        input=source,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )


@pytest.mark.parametrize("target", ["desk", "lab"])
@pytest.mark.parametrize(
    "template",
    [
        "from ops_desk.{target} import thing\n",
        "import ops_desk.{target}\n",
        "from ops_desk import {target}\n",
        "from ops_desk.{target}.sub import thing\n",
    ],
)
def test_oncall_may_not_import_desk_or_lab(template: str, target: str) -> None:
    result = ruff_check(template.format(target=target), ONCALL_PROBE)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TID251" in result.stdout
    assert "ADR-0004" in result.stdout


@pytest.mark.parametrize(
    "source",
    [
        "from .. import desk\n",
        "from ..lab import thing\n",
        # Same-package relative imports are banned too. Ruff's default only
        # bans parent-relative ones, so this probe proves `"all"` is in force.
        "from . import sibling\n",
    ],
)
def test_oncall_may_not_use_relative_imports(source: str) -> None:
    result = ruff_check(source, ONCALL_PROBE)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TID252" in result.stdout


@pytest.mark.parametrize(
    "source",
    [
        "import importlib\nimportlib.import_module('ops_desk.desk')\n",
        "from importlib import import_module\n",
    ],
)
def test_oncall_may_not_import_dynamically(source: str) -> None:
    # A module name in a string is invisible to the absolute-name bans, so
    # importlib.import_module is banned in oncall outright. Its known limits
    # are listed in src/ops_desk/oncall/ruff.toml.
    result = ruff_check(source, ONCALL_PROBE)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TID251" in result.stdout


def test_no_part_of_the_desk_or_lab_comes_in_through_a_shared_module() -> None:
    # Ruff sees only direct imports, and `ops_desk.logs` is shared.
    source = (
        "import sys, ops_desk.oncall.cli\n"
        "print(*(m for m in sys.modules if m.startswith(('ops_desk.desk', 'ops_desk.lab'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""


@pytest.mark.parametrize("package", ["desk", "lab", "oncall"])
@pytest.mark.parametrize(
    "template",
    ["import ops_desk.{0}\n", "from ops_desk import {0}\n", "from ops_desk.{0} import x\n"],
)
def test_a_shared_module_may_not_import_what_shares_it(template: str, package: str) -> None:
    result = ruff_check(template.format(package), "src/ops_desk/logs.py")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TID251" in result.stdout
    assert "ADR-0004" in result.stdout


def test_oncall_may_import_its_own_package() -> None:
    result = ruff_check("from ops_desk.oncall import thing\n", ONCALL_PROBE)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("package", ["desk", "lab"])
def test_the_ban_applies_only_to_oncall(package: str) -> None:
    # The Desk serving the Simulated lab is the intended direction.
    result = ruff_check("from ops_desk.lab import thing\n", f"src/ops_desk/{package}/probe.py")
    assert result.returncode == 0, result.stdout + result.stderr
