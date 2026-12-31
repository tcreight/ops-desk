"""The Base rack: the one fictional rack every Scenario starts from.

This is the only place the Base rack is defined. Everything in it is fictional
(ADR-0001). Hostnames use the reserved `.example` TLD (RFC 2606), and addresses
come from TEST-NET-2, 198.51.100.0/24 (RFC 5737), which is never routed.

The GPU's model name is made up too, and its readings are those of a healthy GPU
under a moderate load.
"""

from __future__ import annotations

import ipaddress

from ops_desk.lab.models import Container, Gpu, Host, HostRole, Rack

_DOMAIN = "base.example"

# TEST-NET-2 (RFC 5737). Every host address in every Scenario must be inside it.
ADDRESS_RANGE = ipaddress.ip_network("198.51.100.0/24")


def fqdn_for(name: str) -> str:
    """A host's fqdn. Always derived, so no Scenario can bring in a real domain."""
    return f"{name}.{_DOMAIN}"


def _host(name: str, role: HostRole, last_octet: int, cpu_cores: int, memory_gib: int) -> Host:
    return Host(
        name=name,
        fqdn=fqdn_for(name),
        role=role,
        address=f"198.51.100.{last_octet}",
        cpu_cores=cpu_cores,
        memory_gib=memory_gib,
    )


def _container(name: str, host: str, service: str) -> Container:
    return Container(name=name, host=host, service=service)


BASE_RACK = Rack(
    hosts=(
        _host("pve-1", "proxmox-node", 11, cpu_cores=16, memory_gib=128),
        _host("pve-2", "proxmox-node", 12, cpu_cores=16, memory_gib=128),
        _host("pve-3", "proxmox-node", 13, cpu_cores=16, memory_gib=128),
        _host("nas-1", "nas", 21, cpu_cores=4, memory_gib=32),
        _host("gpu-1", "gpu-box", 31, cpu_cores=24, memory_gib=256),
    ),
    containers=(
        _container("reverse-proxy", "pve-1", "caddy"),
        _container("dns", "pve-1", "unbound"),
        _container("auth", "pve-1", "authentik"),
        _container("git", "pve-1", "forgejo"),
        _container("ci-runner", "pve-1", "forgejo-runner"),
        _container("metrics", "pve-2", "prometheus"),
        _container("dashboards", "pve-2", "grafana"),
        _container("logs", "pve-2", "loki"),
        _container("alerts", "pve-2", "alertmanager"),
        _container("database", "pve-3", "postgres"),
        _container("cache", "pve-3", "redis"),
        _container("media", "pve-3", "jellyfin"),
        _container("backups", "pve-3", "restic-server"),
        _container("llm", "gpu-1", "ollama"),
        _container("notebooks", "gpu-1", "jupyterlab"),
    ),
    gpus=(
        Gpu(
            host="gpu-1",
            index=0,
            model="Example Compute 48",
            memory_gib=48,
            max_clock_mhz=2600,
            throttle_temperature_c=90,
            temperature_c=64,
            clock_mhz=2550,
            utilization_percent=55,
            memory_used_gib=21,
        ),
    ),
)
