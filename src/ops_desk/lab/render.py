"""Render a Simulated lab's generated state as stable, diffable JSON (ADR-0006).

The render is taken from the lab, not from the Scenario file, so it shows
exactly what the Desk serves. Keys are sorted and each value sits on its own
line, so a change to one generated field shows up as a one-line diff. The
history is denser: one line per metric series and one line per log line.
"""

from __future__ import annotations

import json
from typing import Any

from ops_desk.lab.history import History
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.lab.telemetry import SAMPLE_INTERVAL


def render(lab: SimulatedLab) -> str:
    scenario = lab.scenario
    state: dict[str, Any] = {
        "scenario": scenario.model_dump(mode="json", include={"name", "seed", "lab_clock"}),
        "hosts": [host.model_dump(mode="json") for host in lab.rack.hosts],
        "containers": [container.model_dump(mode="json") for container in lab.rack.containers],
        "gpus": [gpu.model_dump(mode="json") for gpu in lab.list_gpu_statuses()],
        "faults": [fault.model_dump(mode="json") for fault in scenario.faults],
        "incidents": [incident.model_dump(mode="json") for incident in scenario.incidents],
        "history": _render_history(lab.history),
    }
    return json.dumps(state, indent=2, sort_keys=True) + "\n"


def _render_history(history: History) -> dict[str, Any]:
    """One value per line would run to thousands of lines for each Scenario."""
    metrics: dict[str, dict[str, str]] = {}
    for key, values in history.metrics.items():
        metrics.setdefault(key.subject, {})[key.metric] = " ".join(str(v) for v in values)
    return {
        "start": history.timeline.start.isoformat(),
        "end": history.timeline.end.isoformat(),
        "sample_interval_seconds": int(SAMPLE_INTERVAL.total_seconds()),
        "metrics": metrics,
        "logs": [
            f"{line.at.isoformat()} {line.subject} {line.source} {line.level}: {line.message}"
            for line in history.logs
        ],
    }
