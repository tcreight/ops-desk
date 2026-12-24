"""The package and its three subpackages import: the scaffold's placeholder test."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize("name", ["ops_desk", "ops_desk.lab", "ops_desk.desk", "ops_desk.oncall"])
def test_subpackage_imports(name: str) -> None:
    module = importlib.import_module(name)
    assert module.__doc__, f"{name} should say what it is"
