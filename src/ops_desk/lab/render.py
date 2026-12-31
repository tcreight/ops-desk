"""Render a Simulated lab's generated state as stable, diffable JSON (ADR-0006).

The render is taken from the lab, not from the Scenario file, so it shows
exactly what the Desk serves. Keys are sorted and each value sits on its own
line, so a change to one generated field shows up as a one-line diff.
"""

from __future__ import annotations

import json
from typing import Any

from ops_desk.lab.simulated import SimulatedLab


def render(lab: SimulatedLab) -> str:
    scenario = lab.scenario
    state: dict[str, Any] = {
        "scenario": scenario.model_dump(mode="json", include={"name", "seed", "lab_clock"}),
        "hosts": [host.model_dump(mode="json") for host in lab.rack.hosts],
        "containers": [container.model_dump(mode="json") for container in lab.rack.containers],
        "gpus": [gpu.model_dump(mode="json") for gpu in lab.rack.gpus],
        "faults": [fault.model_dump(mode="json") for fault in scenario.faults],
        "incidents": [incident.model_dump(mode="json") for incident in scenario.incidents],
    }
    return json.dumps(state, indent=2, sort_keys=True) + "\n"
