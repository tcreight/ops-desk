"""The Base rack: the one fictional rack every Scenario starts from (ADR-0001)."""

from __future__ import annotations

import ipaddress
from collections import Counter

from ops_desk.lab.base_rack import BASE_RACK

# TEST-NET-2 (RFC 5737): reserved for documentation and never routed, so no
# Base rack address can point at a real machine.
DOCUMENTATION_NET = ipaddress.ip_network("198.51.100.0/24")


def test_hosts_are_three_proxmox_nodes_a_nas_and_a_gpu_box() -> None:
    roles = Counter(host.role for host in BASE_RACK.hosts)
    assert roles == {"proxmox-node": 3, "nas": 1, "gpu-box": 1}


def test_declares_fifteen_containers() -> None:
    assert len(BASE_RACK.containers) == 15


def test_every_container_runs_on_a_host_in_the_rack() -> None:
    host_names = {host.name for host in BASE_RACK.hosts}
    assert {container.host for container in BASE_RACK.containers} <= host_names


def test_the_gpu_box_is_the_only_host_with_a_gpu() -> None:
    gpu_boxes = [host.name for host in BASE_RACK.hosts if host.role == "gpu-box"]
    assert [gpu.host for gpu in BASE_RACK.gpus] == gpu_boxes


def test_the_gpu_is_healthy() -> None:
    # Only a Fault may make a GPU look throttled, so the Base rack's must not.
    (gpu,) = BASE_RACK.gpus
    assert gpu.temperature_c < gpu.throttle_temperature_c - 10
    assert gpu.max_clock_mhz * 0.9 < gpu.clock_mhz <= gpu.max_clock_mhz
    assert 0 <= gpu.utilization_percent <= 100
    assert 0 <= gpu.memory_used_gib <= gpu.memory_gib


def test_host_and_container_names_are_unique() -> None:
    host_names = [host.name for host in BASE_RACK.hosts]
    container_names = [container.name for container in BASE_RACK.containers]
    assert len(set(host_names)) == len(host_names)
    assert len(set(container_names)) == len(container_names)


def test_addresses_are_documentation_only_and_unique() -> None:
    addresses = [ipaddress.ip_address(host.address) for host in BASE_RACK.hosts]
    assert all(address in DOCUMENTATION_NET for address in addresses)
    assert len(set(addresses)) == len(addresses)


def test_hostnames_use_the_reserved_example_tld() -> None:
    # RFC 2606 reserves .example, so no Base rack name can resolve to a real host.
    assert all(host.fqdn.endswith(".example") for host in BASE_RACK.hosts)
