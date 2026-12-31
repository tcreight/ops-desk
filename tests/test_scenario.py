"""Scenario files: a short YAML file of changes from the Base rack (ADR-0006)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ops_desk.lab.base_rack import BASE_RACK
from ops_desk.lab.scenario import BASE_SCENARIO, ScenarioError, load_scenario

HEADER = """\
name: test
seed: 1
lab_clock: 2026-12-01T03:00:00Z
"""


def write(tmp_path: Path, body: str, *, header: str = HEADER) -> Path:
    path = tmp_path / "scenario.yaml"
    path.write_text(header + body)
    return path


def error_for(path: Path) -> str:
    with pytest.raises(ScenarioError) as raised:
        load_scenario(path)
    return str(raised.value)


# --- The packaged base Scenario ---------------------------------------------


def test_the_base_scenario_is_the_base_rack_unchanged() -> None:
    scenario = load_scenario(BASE_SCENARIO)
    assert scenario.name == "base"
    assert scenario.rack == BASE_RACK
    assert scenario.faults == ()


def test_a_scenario_with_no_changes_is_the_base_rack(tmp_path: Path) -> None:
    scenario = load_scenario(write(tmp_path, ""))
    assert scenario.rack == BASE_RACK
    assert scenario.seed == 1
    assert scenario.lab_clock.isoformat() == "2026-12-01T03:00:00+00:00"


# --- Schema errors name the field at fault ----------------------------------


def test_a_wrong_type_names_the_field(tmp_path: Path) -> None:
    message = error_for(
        write(
            tmp_path,
            """\
hosts:
  add:
    - {name: pve-4, role: proxmox-node, address: 198.51.100.14, cpu_cores: lots, memory_gib: 64}
""",
        )
    )
    assert "hosts.add[0].cpu_cores" in message


def test_a_missing_field_is_named(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "", header="name: test\nlab_clock: 2026-12-01T03:00:00Z\n"))
    assert "seed: Field required" in message


def test_an_unknown_key_is_named_not_ignored(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  ad: []\n"))
    assert "hosts.ad: Extra inputs are not permitted" in message


def test_a_lab_clock_without_a_timezone_is_rejected(tmp_path: Path) -> None:
    message = error_for(
        write(tmp_path, "", header="name: test\nseed: 1\nlab_clock: 2026-12-01T03:00:00\n")
    )
    assert "lab_clock" in message
    assert "timezone" in message


def test_a_negative_seed_is_rejected(tmp_path: Path) -> None:
    message = error_for(
        write(tmp_path, "", header="name: t\nseed: -1\nlab_clock: 2026-12-01T03:00:00Z\n")
    )
    assert "seed" in message


def test_invalid_yaml_reports_the_line(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts: [unclosed\n"))
    assert "invalid YAML" in message
    assert "line 5" in message


def test_a_top_level_that_is_not_a_mapping_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- just\n- a list\n")
    assert "must be a mapping" in error_for(path)


def test_a_missing_file_is_a_scenario_error(tmp_path: Path) -> None:
    assert "cannot read" in error_for(tmp_path / "nope.yaml")


def test_every_error_starts_with_the_file_name(tmp_path: Path) -> None:
    path = write(tmp_path, "hosts:\n  ad: []\n")
    assert error_for(path).startswith(f"{path}:")


def test_every_problem_is_listed_not_just_the_first(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  remove: [pve-9]\ncontainers:\n  remove: [x]\n"))
    assert "hosts.remove[0]" in message
    assert "containers.remove[0]" in message


# --- Hosts ------------------------------------------------------------------


def host_names(path: Path) -> list[str]:
    return [host.name for host in load_scenario(path).rack.hosts]


def test_a_scenario_can_add_a_host(tmp_path: Path) -> None:
    scenario = load_scenario(
        write(
            tmp_path,
            """\
hosts:
  add:
    - {name: pve-4, role: proxmox-node, address: 198.51.100.14, cpu_cores: 8, memory_gib: 64}
""",
        )
    )
    added = scenario.rack.hosts[-1]
    assert added.name == "pve-4"
    # The fqdn is derived, never written, so no Scenario can bring in a real domain.
    assert added.fqdn == "pve-4.base.example"
    assert scenario.rack.hosts[:-1] == BASE_RACK.hosts


def test_a_scenario_can_remove_a_host_after_its_containers(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "hosts:\n  remove: [gpu-1]\ncontainers:\n  remove: [llm, notebooks]\n",
    )
    assert host_names(path) == ["pve-1", "pve-2", "pve-3", "nas-1"]


def test_removing_a_host_removes_its_gpus(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "hosts:\n  remove: [gpu-1]\ncontainers:\n  remove: [llm, notebooks]\n",
    )
    assert load_scenario(path).rack.gpus == ()


def test_a_new_host_reusing_a_removed_name_does_not_inherit_its_gpu(tmp_path: Path) -> None:
    # The GPU left with the old machine; the new one only shares its name.
    path = write(
        tmp_path,
        """\
hosts:
  remove: [gpu-1]
  add:
    - {name: gpu-1, role: proxmox-node, address: 198.51.100.31, cpu_cores: 8, memory_gib: 64}
""",
    )
    assert load_scenario(path).rack.gpus == ()


def test_changing_a_host_keeps_its_gpus(tmp_path: Path) -> None:
    path = write(tmp_path, "hosts:\n  change:\n    gpu-1: {memory_gib: 128}\n")
    assert load_scenario(path).rack.gpus == BASE_RACK.gpus


def test_a_scenario_can_change_one_field_of_a_host(tmp_path: Path) -> None:
    scenario = load_scenario(write(tmp_path, "hosts:\n  change:\n    pve-2: {memory_gib: 64}\n"))
    (before,) = (host for host in BASE_RACK.hosts if host.name == "pve-2")
    (after,) = (host for host in scenario.rack.hosts if host.name == "pve-2")
    assert after == before.model_copy(update={"memory_gib": 64})


def test_a_change_is_validated_like_a_new_host(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  change:\n    pve-2: {role: toaster}\n"))
    assert "hosts.change.pve-2.role" in message


def test_a_change_cannot_rename(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  change:\n    pve-2: {name: pve-9}\n"))
    assert "hosts.change.pve-2.name" in message


def test_removing_an_unknown_host_is_an_error(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  remove: [pve-9]\n"))
    assert "hosts.remove[0]: no host named 'pve-9'" in message


def test_changing_an_unknown_host_is_an_error(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  change:\n    pve-9: {cpu_cores: 2}\n"))
    assert "hosts.change.pve-9: no host named 'pve-9'" in message


def test_adding_a_host_that_exists_is_an_error(tmp_path: Path) -> None:
    message = error_for(
        write(
            tmp_path,
            """\
hosts:
  add:
    - {name: pve-1, role: proxmox-node, address: 198.51.100.14, cpu_cores: 8, memory_gib: 64}
""",
        )
    )
    assert "hosts.add[0]: a host named 'pve-1' already exists" in message


def test_removing_a_host_that_still_runs_containers_names_them(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  remove: [gpu-1]\n"))
    assert "hosts.remove[0]" in message
    assert "llm, notebooks" in message


@pytest.mark.parametrize("address", ["192.0.2.14", "not-an-address"])
def test_an_address_outside_the_documentation_range_is_rejected(
    tmp_path: Path, address: str
) -> None:
    # ADR-0001: every Scenario stays fictional, so no real address can get in.
    message = error_for(write(tmp_path, f"hosts:\n  change:\n    pve-2: {{address: {address}}}\n"))
    assert "hosts.change.pve-2.address" in message
    assert "198.51.100.0/24" in message


def test_a_duplicate_address_is_rejected(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  change:\n    pve-2: {address: 198.51.100.11}\n"))
    assert "hosts.change.pve-2.address" in message
    assert "already used by pve-1" in message


# --- Containers -------------------------------------------------------------


def container_hosts(path: Path) -> dict[str, str]:
    return {c.name: c.host for c in load_scenario(path).rack.containers}


def test_a_scenario_can_add_a_container(tmp_path: Path) -> None:
    path = write(
        tmp_path, "containers:\n  add:\n    - {name: vault, host: pve-3, service: openbao}\n"
    )
    assert container_hosts(path)["vault"] == "pve-3"


def test_a_scenario_can_remove_a_container(tmp_path: Path) -> None:
    path = write(tmp_path, "containers:\n  remove: [media]\n")
    assert "media" not in container_hosts(path)


def test_a_scenario_can_move_a_container_to_another_host(tmp_path: Path) -> None:
    path = write(tmp_path, "containers:\n  change:\n    media: {host: pve-2}\n")
    assert container_hosts(path)["media"] == "pve-2"


def test_a_container_can_move_to_a_host_the_scenario_adds(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        """\
hosts:
  add:
    - {name: pve-4, role: proxmox-node, address: 198.51.100.14, cpu_cores: 8, memory_gib: 64}
containers:
  change:
    media: {host: pve-4}
""",
    )
    assert container_hosts(path)["media"] == "pve-4"


def test_a_container_on_a_missing_host_is_an_error(tmp_path: Path) -> None:
    message = error_for(
        write(tmp_path, "containers:\n  add:\n    - {name: vault, host: pve-9, service: openbao}\n")
    )
    assert "containers.add[0].host: no host named 'pve-9'" in message


def test_removing_an_unknown_container_is_an_error(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "containers:\n  remove: [nope]\n"))
    assert "containers.remove[0]: no container named 'nope'" in message


def test_adding_a_container_that_exists_is_an_error(tmp_path: Path) -> None:
    message = error_for(
        write(tmp_path, "containers:\n  add:\n    - {name: dns, host: pve-2, service: unbound}\n")
    )
    assert "containers.add[0]: a container named 'dns' already exists" in message


# --- Faults and Incidents ---------------------------------------------------


def test_no_faults_is_valid(tmp_path: Path) -> None:
    assert load_scenario(write(tmp_path, "faults: []\n")).faults == ()


def test_a_fault_of_an_unknown_type_is_rejected(tmp_path: Path) -> None:
    # A Fault that nothing generates symptoms for fails loudly rather than
    # sitting in a Scenario unnoticed (ADR-0006).
    message = error_for(write(tmp_path, "faults:\n  - {type: gremlins, target: nas-1}\n"))
    assert "faults[0].type: unknown Fault type 'gremlins'; known types: failing-disk" in message


@pytest.mark.parametrize("target", ["pve-9", "database"])
def test_a_failing_disk_needs_a_host_in_the_scenario(tmp_path: Path, target: str) -> None:
    message = error_for(write(tmp_path, f"faults:\n  - {{type: failing-disk, target: {target}}}\n"))
    assert f"faults[0].target: no host named '{target}'" in message


def test_the_same_fault_twice_is_rejected(tmp_path: Path) -> None:
    fault = "  - {type: failing-disk, target: nas-1}\n"
    message = error_for(write(tmp_path, f"faults:\n{fault}{fault}"))
    assert "faults[1]: 'nas-1' already has a Fault of type failing-disk" in message


HOST_DNS = (
    "hosts:\n  add:\n    - {name: dns, role: nas, address: 198.51.100.22, "
    "cpu_cores: 4, memory_gib: 32}\n"
)


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        (
            "containers:\n  add:\n    - {name: nas-1, host: nas-1, service: minio}\n",
            "containers.add[0].name: 'nas-1' is also the name of a host",
        ),
        (HOST_DNS, "hosts.add[0].name: 'dns' is also the name of a container"),
        # Both are new: one problem, not two.
        (
            HOST_DNS.replace("dns", "wiki")
            + "containers:\n  add:\n    - {name: wiki, host: nas-1, service: wiki}\n",
            "containers.add[0].name: 'wiki' is also the name of a host",
        ),
    ],
    ids=["a new container", "a new host", "both new"],
)
def test_a_host_and_a_container_cannot_share_a_name(
    tmp_path: Path, body: str, problem: str
) -> None:
    # Metrics, logs and Incidents find a host or container by name alone.
    path = write(tmp_path, body)
    assert error_for(path) == f"{path}: {problem}"


def test_a_host_can_take_the_name_of_a_removed_container(tmp_path: Path) -> None:
    path = write(tmp_path, HOST_DNS + "containers:\n  remove: [dns]\n")
    assert host_names(path)[-1] == "dns"


def test_an_incident_is_loaded(tmp_path: Path) -> None:
    scenario = load_scenario(
        write(
            tmp_path,
            """\
incidents:
  - {id: INC-1, summary: pve-2 memory pressure, fired_at: 2026-12-01T02:55:00Z, subject: pve-2}
  - {id: INC-2, summary: "why is the media server slow?", fired_at: 2026-12-01T03:00:00Z}
""",
        )
    )
    first, free_form = scenario.incidents
    assert (first.id, first.subject) == ("INC-1", "pve-2")
    assert free_form.subject is None


def test_an_incident_after_the_lab_clock_is_rejected(tmp_path: Path) -> None:
    message = error_for(
        write(
            tmp_path,
            "incidents:\n  - {id: INC-1, summary: s, fired_at: 2026-12-01T03:00:01Z}\n",
        )
    )
    assert "incidents[0].fired_at" in message
    assert "after the Lab clock" in message


def test_an_incident_before_the_history_is_rejected(tmp_path: Path) -> None:
    # The On-call agent couldn't look at the moment the alert fired.
    message = error_for(
        write(
            tmp_path,
            "incidents:\n  - {id: INC-1, summary: s, fired_at: 2026-11-30T02:59:59Z}\n",
        )
    )
    assert "incidents[0].fired_at" in message
    assert "before the history begins" in message


def test_a_lab_clock_with_no_room_for_history_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "early.yaml"
    path.write_text("name: early\nseed: 1\nlab_clock: 0001-01-01T00:00:00Z\n")
    assert "lab_clock: " in error_for(path)


def test_a_lab_clock_with_no_room_for_history_hides_no_other_problem(tmp_path: Path) -> None:
    path = tmp_path / "early.yaml"
    path.write_text(
        """\
name: early
seed: 1
lab_clock: 0001-01-01T00:00:00Z
incidents:
  - {id: INC-1, summary: a, fired_at: 0001-01-01T00:00:01Z, subject: pve-9}
  - {id: INC-1, summary: a failing disk, fired_at: 0001-01-01T00:00:00Z}
"""
    )
    message = error_for(path)
    assert "5 problems" in message
    assert "lab_clock: 0001-01-01T00:00:00+00:00 leaves no room" in message
    assert "incidents[0].fired_at: 0001-01-01T00:00:01+00:00 is after the Lab clock" in message
    assert "incidents[0].subject: no host or container named 'pve-9'" in message
    assert "incidents[1].id: duplicate Incident id 'INC-1'" in message
    assert "incidents[1].summary: names the Fault type 'failing-disk'" in message


def test_an_incident_on_something_not_in_the_lab_is_rejected(tmp_path: Path) -> None:
    message = error_for(
        write(
            tmp_path,
            "incidents:\n  - {id: INC-1, summary: s, fired_at: 2026-12-01T02:00:00Z, subject: pve-9}\n",
        )
    )
    assert "incidents[0].subject: no host or container named 'pve-9'" in message


def test_incident_ids_are_unique(tmp_path: Path) -> None:
    message = error_for(
        write(
            tmp_path,
            """\
incidents:
  - {id: INC-1, summary: a, fired_at: 2026-12-01T02:00:00Z}
  - {id: INC-1, summary: b, fired_at: 2026-12-01T02:00:00Z}
""",
        )
    )
    assert "incidents[1].id: duplicate Incident id 'INC-1'" in message


def incident(**fields: str) -> str:
    """An `incidents` block with one Incident. JSON is YAML, so any text is safe to quote."""
    base = {"id": "INC-1", "summary": "s", "fired_at": "2026-12-01T02:00:00Z"}
    return f"incidents: {json.dumps([base | fields])}\n"


@pytest.mark.parametrize("field", ["id", "summary"])
@pytest.mark.parametrize(
    ("text", "fault_type"),
    [
        ("failing-disk", "failing-disk"),
        ("pve-3 has a Failing Disk", "failing-disk"),
        ("FAILING_DISK on pve-3", "failing-disk"),
        ("raised by FailingDisk", "failing-disk"),
        ("inc-failingdisk-1", "failing-disk"),
        ("two failing  disks", "failing-disk"),
        ("failing.disk/pve-3", "failing-disk"),
        ("failing\u200bdisk", "failing-disk"),
        ("is a throttled GPU the cause?", "throttled-gpu"),
        ("ThrottledGpu", "throttled-gpu"),
        ("FailingDiskFault", "failing-disk"),
        ("failingdiskfault", "failing-disk"),
        ("failing__disk", "failing-disk"),
        # A dash to some authors, but a typing slip to others: refused to be safe.
        ("failing--disk", "failing-disk"),
        ("failing\u200b\u200bdisk", "failing-disk"),
        ("a throttled GPUFault", "throttled-gpu"),
        ("oom-looping-container", "oom-looping-container"),
        ("two OOM-looping containers", "oom-looping-container"),
        ("OomLoopingContainer", "oom-looping-container"),
        ("oom__looping--container", "oom-looping-container"),
        ("filling-nas-volume", "filling-nas-volume"),
        ("a filling NAS volume", "filling-nas-volume"),
        ("FillingNASVolumeFault", "filling-nas-volume"),
        # Full-width letters, which a client may show like plain ones.
        ("\uff46\uff41\uff49\uff4c\uff49\uff4e\uff47 disk", "failing-disk"),
    ],
)
def test_an_incident_cannot_name_a_fault_type(
    tmp_path: Path, field: str, text: str, fault_type: str
) -> None:
    # get_incident serves both, and the On-call agent must not be told the answer.
    message = error_for(write(tmp_path, incident(**{field: text})))
    assert f"incidents[0].{field}: names the Fault type '{fault_type}'" in message


@pytest.mark.parametrize(
    "summary",
    [
        "pve-3 disk I/O latency above 200 ms",
        "gpu-1 GPU clock below 2000 MHz",
        "nas-1 disk has 3 reallocated sectors",
        "nightly backup failing, disk latency high",
        "backup failing - disk latency high",
        "backup failing (disk latency high)",
        "backup failing \u2014 disk full?",
        "backup failing\u2014disk full?",
        "jobs failing\ndisk latency high",
        "backup failing -- disk latency high",
        "backup failing... disk latency high",
        "backup failing...disk latency high",
        "auth container restarted 3 times in 4 hours",
        "auth container was OOM killed and is restarting in a loop",
        "nas-1 volume usage above 90 percent",
        "is the volume on the NAS filling up?",
        "PXE failing diskless boot",
        "PXE FAILING DISKLESS BOOT",
        "is the disk in pve-3 failing?",
        "why is the media server slow?",
    ],
)
def test_an_incident_can_describe_a_symptom_or_ask_a_question(tmp_path: Path, summary: str) -> None:
    (loaded,) = load_scenario(write(tmp_path, incident(summary=summary))).incidents
    assert loaded.summary == summary


@pytest.mark.parametrize(
    ("body", "path"),
    [
        (HOST_DNS.replace("dns", "failing-disk"), "hosts.add[0].name"),
        (
            "containers: {add: [{name: throttled_gpu, host: nas-1, service: x}]}\n",
            "containers.add[0].name",
        ),
        (
            "containers: {add: [{name: x, host: nas-1, service: FailingDisk}]}\n",
            "containers.add[0].service",
        ),
        (
            "containers: {change: {dns: {service: throttled-gpu}}}\n",
            "containers.change.dns.service",
        ),
    ],
)
def test_no_name_or_service_can_name_a_fault_type(tmp_path: Path, body: str, path: str) -> None:
    # list_hosts and list_containers serve them, so they leak like a summary does.
    file = write(tmp_path, body)
    assert error_for(file).startswith(f"{file}: {path}: names the Fault type")


# --- Review round 1 ---------------------------------------------------------


def test_a_duplicate_top_level_key_is_an_error_not_a_dropped_block(tmp_path: Path) -> None:
    # YAML parsers keep the last copy of a repeated key and drop the rest, so
    # without this check `remove: [gpu-1]` would vanish without a word.
    message = error_for(
        write(
            tmp_path,
            """\
hosts:
  remove: [gpu-1]
hosts:
  change:
    pve-2: {memory_gib: 64}
""",
        )
    )
    assert "invalid YAML at line 6, column 1: duplicate key 'hosts'" in message


def test_a_duplicate_key_inside_a_block_is_an_error(tmp_path: Path) -> None:
    message = error_for(
        write(tmp_path, "hosts:\n  change: {pve-2: {memory_gib: 64}, pve-2: {memory_gib: 32}}\n")
    )
    assert "invalid YAML at line 5, column 37: duplicate key 'pve-2'" in message


@pytest.mark.parametrize(
    ("header", "field"),
    [
        ("name: t\nseed: true\nlab_clock: 2026-12-01T03:00:00Z\n", "seed"),
        ("name: t\nseed: '3'\nlab_clock: 2026-12-01T03:00:00Z\n", "seed"),
    ],
)
def test_integers_are_not_coerced_from_bools_or_strings(
    tmp_path: Path, header: str, field: str
) -> None:
    assert f"{field}: Input should be a valid integer" in error_for(
        write(tmp_path, "", header=header)
    )


def test_host_integers_are_not_coerced_from_strings(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  change:\n    pve-2: {cpu_cores: '8'}\n"))
    assert "hosts.change.pve-2.cpu_cores: Input should be a valid integer" in message


def test_an_added_container_needs_a_name_and_a_service(tmp_path: Path) -> None:
    message = error_for(
        write(tmp_path, "containers:\n  add:\n    - {name: '', host: pve-1, service: ''}\n")
    )
    assert "containers.add[0].name" in message
    assert "containers.add[0].service" in message


def test_removing_the_same_host_twice_says_so(tmp_path: Path) -> None:
    message = error_for(
        write(
            tmp_path,
            "hosts:\n  remove: [gpu-1, gpu-1]\ncontainers:\n  remove: [llm, notebooks]\n",
        )
    )
    assert "hosts.remove[1]: 'gpu-1' is already listed at hosts.remove[0]" in message


def test_removing_the_same_container_twice_says_so(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "containers:\n  remove: [dns, dns]\n"))
    assert "containers.remove[1]: 'dns' is already listed at containers.remove[0]" in message


def test_a_change_key_that_is_not_a_name_reads_clearly(tmp_path: Path) -> None:
    message = error_for(write(tmp_path, "hosts:\n  change:\n    1: {cpu_cores: 2}\n"))
    assert "hosts.change.1 (the key): Input should be a valid string" in message
