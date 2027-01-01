"""Look at the replay pages on this machine, with no accounts and nothing to set up:

    uv run python -m tests.replay_demo          # then open http://127.0.0.1:8000/replay

It starts a throwaway Postgres, stores a few Investigations in it the way the On-call
agent does (over `POST /investigations`, from a real Desk for each Scenario), and serves
the pages. Ctrl-C stops it and deletes the database.

**These are scripted, not live runs.** The tools' answers are real. The model's side, its
tool calls, Remarks, Findings and token counts, is written by hand below. The name given to
the model says so, and the pages put a label on every Investigation whose model has such a
name.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import httpx2
import uvicorn

from ops_desk.desk.app import create_app
from ops_desk.desk.auth import INVESTIGATIONS_WRITE, LAB_READ
from ops_desk.desk.database import Database
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.desk.migrate import migrate
from ops_desk.desk.slow_readers import DropsSlowReaders
from ops_desk.lab.scenario import BASE_SCENARIO, load_scenario, packaged_scenarios
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall.cli import investigate_on_desk, parse_args
from ops_desk.oncall.desk_login import TOKEN_VARIABLE, desk_login
from ops_desk.oncall.desk_report import report_body, report_url
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.model import ModelTurn
from ops_desk.oncall.records import Finding, TokenUsage
from tests.helpers import running_desk_with_auth
from tests.scripted_model import SAMPLE_SCRIPT, ScriptedModel, asks, concludes
from tests.throwaway_postgres import new_database, throwaway_server

SCRIPTED = "scripted by hand, not a live model"


@dataclass(frozen=True)
class Example:
    scenario: str
    script: Sequence[ModelTurn | Exception]
    # Whose prices to use. No price is known for the second.
    priced_as: str = "claude-sonnet-5-5"


def _series(subject: str, metric: str) -> tuple[str, dict[str, Any]]:
    return "get_metric_series", {"subject": subject, "metric": metric}


def _tokens(cache_write: int, cache_read: int, output: int) -> TokenUsage:
    return TokenUsage(
        uncached_input=3, cache_write=cache_write, cache_read=cache_read, output=output
    )


# Oldest first. The list shows the newest at the top.
EXAMPLES = (
    # Ends without a Finding, and at a price nobody knows.
    Example(
        "throttled-gpu",
        [
            asks(
                _series("gpu-1", "gpu_clock_mhz"),
                ("get_gpu_status", {"host": "gpu-1"}),
                usage=_tokens(4100, 0, 260),
                remark="First, whether the clock is low now, and since when.",
            ),
            InvestigationStoppedError("couldn't reach the model API"),
        ],
        priced_as="a model without a price",
    ),
    # Nothing is wrong, and nothing to do. No Remarks either, which is common.
    Example(
        "false-alarm",
        [
            asks(
                _series("nas-1", "disk_reallocated_sectors"),
                _series("nas-1", "disk_pending_sectors"),
                _series("nas-1", "disk_io_latency_ms"),
                usage=_tokens(4100, 0, 290),
            ),
            asks(
                ("search_logs", {"subject": "nas-1", "text": "smartd"}),
                usage=_tokens(3600, 4100, 120),
            ),
            concludes(
                Finding(
                    evidence=[
                        "Reallocated sectors on nas-1 stood at 3 for the whole 24 hours. The count"
                        " never rose.",
                        "No sector was pending at any point.",
                        "Disk I/O latency stayed between 1.4 and 3.3 ms.",
                        "smartd logged one periodic check, at 2026-12-01T01:48:36Z, at 34 C and"
                        " without a complaint.",
                    ],
                    diagnosis="Nothing is wrong. The three reallocated sectors are old and the"
                    " count is not growing, which is normal for a healthy disk. The alert repeats a"
                    " fact that has been true all day.",
                    recommended_actions=[],
                ),
                usage=_tokens(400, 7700, 330),
            ),
        ],
    ),
    # A wrong turn (a tool error) on the way.
    Example(
        "oom-looping-container",
        [
            asks(
                _series("auth", "restart_count"),
                _series("auth", "memory_usage_percent"),
                usage=_tokens(4100, 0, 240),
                remark="When did the restarts happen, and what was the container doing just before"
                " each one?",
            ),
            asks(
                ("get_host", {"name": "auth"}),
                usage=_tokens(3300, 4100, 90),
                remark="Memory climbs towards the limit and drops at every restart. I need the host"
                " it runs on, for the kernel’s side of it.",
            ),
            asks(("get_container", {"name": "auth"}), usage=_tokens(160, 7400, 80)),
            asks(
                ("search_logs", {"subject": "pve-1", "text": "container auth"}),
                _series("pve-1", "memory_usage_percent"),
                usage=_tokens(110, 7600, 170),
                remark="If the kernel killed it for its own limit, the host’s memory should look"
                " normal.",
            ),
            concludes(
                Finding(
                    evidence=[
                        "auth restarted five times between 2026-11-30T20:51Z and"
                        " 2026-12-01T02:32Z. Its restart count went from 2 to 7.",
                        "Its memory use was steady near 33 percent of its limit until"
                        " 2026-11-30T19:00Z. Since then it climbs to nearly 100 percent before each"
                        " restart, and starts again from low.",
                        "The kernel on pve-1 logged “Memory cgroup out of memory: Killed process"
                        " (authentik)” at each restart, against a limit of 1048576 kB.",
                        "pve-1 itself stayed between 42 and 48 percent memory use.",
                    ],
                    diagnosis="The authentik process in the auth container is leaking memory. It"
                    " grows to the container’s 1 GiB limit, the kernel kills it, it restarts, and it"
                    " grows again. The host has memory to spare, so this is the container’s own"
                    " limit and not pressure from its neighbours. I am confident of the loop. What"
                    " in authentik leaks can’t be seen from here.",
                    recommended_actions=[
                        "Find out what changed in auth at about 2026-11-30T19:00Z, such as a new"
                        " version or a new client, and undo it if you can.",
                        "Until then, raise the container’s memory limit to make the restarts rarer."
                        " It won’t stop the leak.",
                        "Expect logins to fail for a moment at each restart.",
                    ],
                ),
                usage=_tokens(2900, 7700, 610),
            ),
        ],
    ),
    # The run in sample_report.txt, with Remarks.
    Example(
        "failing-disk",
        [
            dataclasses.replace(turn, remark=remark)
            for turn, remark in zip(
                SAMPLE_SCRIPT,
                (
                    "Latency on one host. I’ll look at how it developed, what pve-3 logged, and"
                    " what runs there.",
                    "It climbs steadily and the kernel reports read errors on sda. If the disk"
                    " itself is going, its reallocated sectors should rise too, and a similar host"
                    " should look normal.",
                    "",
                ),
                strict=True,
            )
        ],
    ),
)


async def store(database: Database, example: Example) -> str:
    """Investigate, report to a Desk on that Scenario, and return the id it was given."""
    lab = SimulatedLab(load_scenario(packaged_scenarios()[example.scenario]))
    desk_store = InvestigationStore(database, example.scenario)
    async with running_desk_with_auth(lab, store=desk_store) as (url, issuer):
        token = issuer.token(scope=f"{LAB_READ} {INVESTIGATIONS_WRITE}")
        login = desk_login({TOKEN_VARIABLE: token}, url, may_ask=False)
        model = ScriptedModel(example.script, name=example.priced_as)
        investigation = await investigate_on_desk(parse_args(["--desk", url]), model, login)
        # Only now, because the name decides the price.
        investigation = investigation.model_copy(update={"model": SCRIPTED})
        async with httpx2.AsyncClient(auth=login.auth, timeout=30) as client:
            body = report_body(investigation, uuid4())
            answer = (await client.post(report_url(url), content=body)).raise_for_status()
    return str(answer.json()["id"])


async def store_all(database: Database) -> None:
    for example in EXAMPLES:
        await store(database, example)


def main() -> None:
    parser = argparse.ArgumentParser(prog="replay_demo", description="Serve the replay pages.")
    parser.add_argument("--port", type=int, default=8000)
    port = int(parser.parse_args().port)
    with throwaway_server({}) as server, new_database(server) as database:
        migrate(database)
        asyncio.run(store_all(database))
        app = create_app(
            SimulatedLab(load_scenario(BASE_SCENARIO)), store=InvestigationStore(database, "base")
        )
        sys.stdout.write(f"\nScripted Investigations, at http://127.0.0.1:{port}/replay\n\n")
        sys.stdout.flush()
        uvicorn.run(app, host="127.0.0.1", port=port, http=DropsSlowReaders, log_level="warning")


if __name__ == "__main__":
    main()
