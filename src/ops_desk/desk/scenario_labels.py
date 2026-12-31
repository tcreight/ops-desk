"""What the public pages call each Scenario.

A Scenario's name often gives its Fault away (`failing-disk`), and whoever reads a
replay hasn't been told whether the Finding is right. So the pages show a number.

A new packaged Scenario needs a line here, which a test checks. Take the next free
number, and never change one: people may have quoted it. The order means nothing.
"""

from __future__ import annotations

from collections.abc import Mapping

SCENARIO_NUMBERS: Mapping[str, int] = {
    "base": 1,
    "reshaped-rack": 2,
    "throttled-gpu": 3,
    "false-alarm": 4,
    "failing-disk": 5,
    "oom-looping-container": 6,
    "filling-nas-volume": 7,
}

# For a Scenario file of somebody's own. Its name could give just as much away.
UNLISTED = "Unlisted Scenario"


def public_label(scenario: str) -> str:
    number = SCENARIO_NUMBERS.get(scenario)
    return UNLISTED if number is None else f"Scenario {number}"
