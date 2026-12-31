"""Scenario files: a short YAML file of changes from the Base rack (ADR-0006).

A Scenario file declares only what differs from the Base rack, plus its seed,
its Lab clock (ADR-0003), its Faults and its Incidents. Loading one runs two
stages, and both report every problem with the field at fault:

1. Shape: `ScenarioFile` checks types, required fields and unknown keys.
2. Meaning: applying the changes to the Base rack checks that every name it
   refers to exists, that nothing is left orphaned, and that every address
   stays fictional (ADR-0001).

The result is a `Scenario`: the fixed state a Simulated lab serves.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from collections.abc import Hashable, Sequence
from datetime import datetime
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    Strict,
    ValidationError,
)

from ops_desk.lab.base_rack import ADDRESS_RANGE, BASE_RACK, fqdn_for
from ops_desk.lab.fault_types import KNOWN_FAULT_TYPES
from ops_desk.lab.models import Container, Fault, Gpu, Host, HostRole, Incident, Rack
from ops_desk.lab.telemetry import Timeline

# The packaged Scenarios ship inside the package, so an installed Desk (and its
# Docker image) finds them without a separate copy step.
SCENARIOS: Traversable = files("ops_desk") / "scenarios"
BASE_SCENARIO: Traversable = SCENARIOS / "base.yaml"


def packaged_scenarios() -> dict[str, Traversable]:
    """Every packaged Scenario file by name (its file name without `.yaml`), sorted."""
    entries = sorted(SCENARIOS.iterdir(), key=lambda entry: entry.name)
    return {e.name.removesuffix(".yaml"): e for e in entries if e.name.endswith(".yaml")}


class ScenarioError(ValueError):
    """A Scenario file that can't be loaded. Lists every problem, each with its field."""

    def __init__(self, source: str, problems: Sequence[str]) -> None:
        self.source = source
        self.problems = tuple(problems)
        if len(self.problems) == 1:
            message = f"{source}: {self.problems[0]}"
        else:
            listed = "\n".join(f"  {problem}" for problem in self.problems)
            message = f"{source}: {len(self.problems)} problems\n{listed}"
        super().__init__(message)


# --- Stage 1: the file's shape ----------------------------------------------


# A new text field that a Desk tool will serve must also be listed in
# `_Builder._check_no_text_names_a_fault_type`, or it could give the answer away.
class _FileModel(BaseModel):
    # extra="forbid": a misspelt key is an error, never silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")


# Strict, so `true` or `"8"` is an error rather than quietly becoming 1 or 8.
# (Strict for the whole model would also refuse YAML lists for tuple fields.)
type _Count = Annotated[int, Strict(), Field(gt=0)]
type _Seed = Annotated[int, Strict(), Field(ge=0)]


class HostAdd(_FileModel):
    """A new host. Its fqdn is derived from its name, never written."""

    name: str = Field(min_length=1)
    role: HostRole
    address: str
    cpu_cores: _Count
    memory_gib: _Count


class HostChange(_FileModel):
    """New values for some of a host's fields. No `name`: a rename is a remove plus an add."""

    role: HostRole | None = None
    address: str | None = None
    cpu_cores: _Count | None = None
    memory_gib: _Count | None = None


class HostChanges(_FileModel):
    add: tuple[HostAdd, ...] = ()
    remove: tuple[str, ...] = ()
    change: dict[str, HostChange] = Field(default_factory=dict[str, HostChange])


class ContainerAdd(_FileModel):
    """A new container."""

    name: str = Field(min_length=1)
    host: str
    service: str = Field(min_length=1)


class ContainerChange(_FileModel):
    """New values for some of a container's fields. No `name`, as for hosts."""

    host: str | None = None
    service: str | None = None


class ContainerChanges(_FileModel):
    add: tuple[ContainerAdd, ...] = ()
    remove: tuple[str, ...] = ()
    change: dict[str, ContainerChange] = Field(default_factory=dict[str, ContainerChange])


class ScenarioFile(_FileModel):
    """A Scenario file exactly as written, before its changes are applied."""

    name: str = Field(min_length=1)
    seed: _Seed
    lab_clock: AwareDatetime
    hosts: HostChanges = HostChanges()
    containers: ContainerChanges = ContainerChanges()
    faults: tuple[Fault, ...] = ()
    incidents: tuple[Incident, ...] = ()


# --- The result -------------------------------------------------------------


class Scenario(BaseModel):
    """A fixed, reproducible state of a Simulated lab, built from a Scenario file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    seed: int
    lab_clock: AwareDatetime
    rack: Rack
    faults: tuple[Fault, ...]
    incidents: tuple[Incident, ...]


def load_scenario(source: Path | Traversable) -> Scenario:
    """Read, validate and build the Scenario in `source`. Raises `ScenarioError`."""
    label = str(source)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as error:
        raise ScenarioError(label, [f"cannot read the file: {error.strerror or error}"]) from error

    data = _parse_yaml(label, text)
    try:
        scenario_file = ScenarioFile.model_validate(data)
    except ValidationError as error:
        problems = [f"{_field_path(e['loc'])}: {e['msg']}" for e in error.errors()]
        raise ScenarioError(label, problems) from error

    builder = _Builder(scenario_file)
    scenario = builder.build()
    if builder.problems:
        raise ScenarioError(label, builder.problems)
    return scenario


class _UniqueKeyLoader(yaml.SafeLoader):
    """A SafeLoader that refuses a repeated mapping key.

    Plain YAML loaders keep the last copy of a repeated key and drop the rest,
    so a second `hosts:` block would silently erase the first (ADR-0006: fail
    loudly). It subclasses SafeLoader, so it builds plain data and never runs code.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen: set[Hashable] = set()
        for key_node, _value_node in node.value:
            # The stub leaves construct_object's `node` untyped.
            key = self.construct_object(key_node, deep=deep)  # pyright: ignore[reportUnknownMemberType]
            # An unhashable key is left to the base class, which already rejects it.
            if isinstance(key, Hashable):
                if key in seen:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"duplicate key '{key}'",
                        key_node.start_mark,
                    )
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _parse_yaml(label: str, text: str) -> dict[str, Any]:
    try:
        # Never yaml.load with a full Loader: a Scenario file is data, and the
        # full loader can run code. _UniqueKeyLoader is a SafeLoader.
        data: Any = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as error:
        where = ""
        problem = str(error)
        if isinstance(error, yaml.MarkedYAMLError):
            if error.problem_mark is not None:
                mark = error.problem_mark
                where = f" at line {mark.line + 1}, column {mark.column + 1}"
            problem = error.problem or problem
        raise ScenarioError(label, [f"invalid YAML{where}: {problem}"]) from error
    if not isinstance(data, dict):
        raise ScenarioError(label, ["the top level must be a mapping of Scenario fields"])
    return data  # pyright: ignore[reportUnknownVariableType]


def _field_path(loc: tuple[int | str, ...]) -> str:
    """Turn a pydantic error location into `hosts.add[0].cpu_cores`.

    Pydantic marks an error in a dict's key with a trailing "[key]" after the
    key itself, which may be an int: render that as `hosts.change.1 (the key)`
    rather than as a list index.
    """
    path = ""
    for index, part in enumerate(loc):
        if part == "[key]":
            path += " (the key)"
            continue
        is_dict_key = loc[index + 1 : index + 2] == ("[key]",)
        if isinstance(part, int) and not is_dict_key:
            path += f"[{part}]"
        else:
            path += f".{part}" if path else str(part)
    return path or "(top level)"


# What may stand between two words of one name: spaces, one full stop, or a run
# of marks such as hyphens, underscores, slashes or zero-width spaces. A line
# break, bracket, dash with spaces around it, or sentence punctuation starts a
# new clause instead, and so does an ellipsis.
#
# `--` without spaces counts as part of a name, although some authors type it for
# a dash. Refusing "backup failing--disk full" costs its author a space or a
# comma; letting `failing--disk` through would tell the agent the answer.
_JOINER = r"(?:[^\S\r\n]+|\.|(?:[^\w\s.,;!?()\[\]{}\u2014]|_)+)?"
# The end of a word, or the next hump of CamelCase as in `FailingDiskFault`, or
# after an acronym as in `GPUFault`.
_WORD_END = r"(?:(?![^\W\d_])|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]))"


def _named_fault_type(text: str) -> str | None:
    """The Fault type that `text` names in any spelling, or None.

    `failing-disk`, "Failing Disks" and `FailingDisk` all name one. Symptom
    wording doesn't: "backup failing - disk latency high" is two clauses, and
    "failing diskless boot" has another word. This catches slips, not an author
    set on getting past it.
    """
    # NFKC turns full-width letters and other compatibility forms into plain ones.
    plain = unicodedata.normalize("NFKC", text)
    for name in KNOWN_FAULT_TYPES:
        words = [re.escape(word) for word in name.split("-")]
        # Run together, no ordinary word contains the name, so it counts anywhere.
        if re.search("".join(words), plain, re.IGNORECASE):
            return name
        spaced = f"(?<![^\\W\\d_])(?i:{_JOINER.join(words)}s?){_WORD_END}"
        if re.search(spaced, plain):
            return name
    return None


# --- Stage 2: applying the changes to the Base rack -------------------------


class _Builder:
    """Applies a Scenario file's changes to the Base rack, collecting every problem.

    Order: hosts first (remove, change, add), then containers (remove, change,
    add), so a container can move onto a host the same Scenario adds. Checks
    that span both, such as orphaned containers and addresses, run last.
    """

    def __init__(self, scenario_file: ScenarioFile) -> None:
        self._file = scenario_file
        self.problems: list[str] = []
        # Dicts keep insertion order: Base rack order, changes in place,
        # additions appended in file order.
        self._hosts: dict[str, Host] = {host.name: host for host in BASE_RACK.hosts}
        self._containers: dict[str, Container] = {c.name: c for c in BASE_RACK.containers}
        self._gpus: tuple[Gpu, ...] = BASE_RACK.gpus
        # Where each new or changed value came from, so a later check can name
        # the field that caused it.
        self._added_host_name_paths: dict[str, str] = {}
        self._added_container_name_paths: dict[str, str] = {}
        self._address_paths: dict[str, str] = {}
        self._container_host_paths: dict[str, str] = {}
        self._removed_host_paths: dict[str, str] = {}

    def build(self) -> Scenario:
        self._apply_hosts()
        self._apply_containers()
        self._check_container_hosts()
        self._check_shared_names()
        self._check_no_text_names_a_fault_type()
        self._check_addresses()
        rack = Rack(
            hosts=tuple(self._hosts.values()),
            containers=tuple(self._containers.values()),
            gpus=self._gpus,
        )
        self._check_faults(rack)
        self._check_incidents()
        return Scenario(
            name=self._file.name,
            seed=self._file.seed,
            lab_clock=self._file.lab_clock,
            rack=rack,
            faults=self._file.faults,
            incidents=self._file.incidents,
        )

    def _apply_hosts(self) -> None:
        changes = self._file.hosts
        listed: dict[str, str] = {}
        for index, name in enumerate(changes.remove):
            path = f"hosts.remove[{index}]"
            if name in listed:
                self.problems.append(f"{path}: '{name}' is already listed at {listed[name]}")
                continue
            listed[name] = path
            if self._hosts.pop(name, None) is None:
                self.problems.append(f"{path}: no host named '{name}' in the Base rack")
            else:
                self._removed_host_paths[name] = path
                # A GPU is part of its machine, so it goes too. Dropping it here,
                # not in a later check, means a new host that reuses the name
                # doesn't inherit it.
                self._gpus = tuple(gpu for gpu in self._gpus if gpu.host != name)

        for name, change in changes.change.items():
            path = f"hosts.change.{name}"
            old = self._hosts.get(name)
            if old is None:
                self.problems.append(f"{path}: no host named '{name}' to change")
                continue
            # model_validate, not model_copy(update=...): model_copy skips
            # validation, and a changed host must pass the same rules as a new one.
            self._hosts[name] = Host.model_validate(
                old.model_dump() | change.model_dump(exclude_none=True)
            )
            if change.address is not None:
                self._address_paths[name] = f"{path}.address"

        for index, added in enumerate(changes.add):
            path = f"hosts.add[{index}]"
            if added.name in self._hosts:
                self.problems.append(f"{path}: a host named '{added.name}' already exists")
                continue
            self._hosts[added.name] = Host(
                name=added.name,
                fqdn=fqdn_for(added.name),
                role=added.role,
                address=added.address,
                cpu_cores=added.cpu_cores,
                memory_gib=added.memory_gib,
            )
            self._added_host_name_paths[added.name] = f"{path}.name"
            self._address_paths[added.name] = f"{path}.address"

    def _apply_containers(self) -> None:
        changes = self._file.containers
        listed: dict[str, str] = {}
        for index, name in enumerate(changes.remove):
            path = f"containers.remove[{index}]"
            if name in listed:
                self.problems.append(f"{path}: '{name}' is already listed at {listed[name]}")
                continue
            listed[name] = path
            if self._containers.pop(name, None) is None:
                self.problems.append(f"{path}: no container named '{name}' in the Base rack")

        for name, change in changes.change.items():
            path = f"containers.change.{name}"
            old = self._containers.get(name)
            if old is None:
                self.problems.append(f"{path}: no container named '{name}' to change")
                continue
            self._containers[name] = Container.model_validate(
                old.model_dump() | change.model_dump(exclude_none=True)
            )
            if change.host is not None:
                self._container_host_paths[name] = f"{path}.host"

        for index, added in enumerate(changes.add):
            path = f"containers.add[{index}]"
            if added.name in self._containers:
                self.problems.append(f"{path}: a container named '{added.name}' already exists")
                continue
            self._containers[added.name] = Container(
                name=added.name, host=added.host, service=added.service
            )
            self._added_container_name_paths[added.name] = f"{path}.name"
            self._container_host_paths[added.name] = f"{path}.host"

    def _check_container_hosts(self) -> None:
        # A Base rack container left on a removed host: report it at the
        # removal, which is the line the author needs to fix.
        orphans: dict[str, list[str]] = {}
        for container in self._containers.values():
            if container.host in self._hosts:
                continue
            path = self._container_host_paths.get(container.name)
            if path is not None:
                self.problems.append(f"{path}: no host named '{container.host}'")
            else:
                orphans.setdefault(container.host, []).append(container.name)
        for host, names in orphans.items():
            self.problems.append(
                f"{self._removed_host_paths[host]}: host '{host}' still runs containers "
                f"{', '.join(names)}; remove them or move them to another host too"
            )

    def _check_shared_names(self) -> None:
        # Incidents, metrics and logs name a host or container by name alone,
        # so one name must never mean both.
        # No Base rack name is shared, so at least one of the two is an addition.
        for name in self._containers:
            if name not in self._hosts:
                continue
            path = self._added_container_name_paths.get(name)
            if path is not None:
                self.problems.append(f"{path}: '{name}' is also the name of a host")
            else:
                path = self._added_host_name_paths[name]
                self.problems.append(f"{path}: '{name}' is also the name of a container")

    def _check_no_text_names_a_fault_type(self) -> None:
        # The Desk's tools serve all of this text to the On-call agent, and only
        # the grader may know the Fault.
        texts: list[tuple[str, str]] = []
        for index, host in enumerate(self._file.hosts.add):
            texts.append((f"hosts.add[{index}].name", host.name))
        for name, change in self._file.containers.change.items():
            texts.append((f"containers.change.{name}.service", change.service or ""))
        for index, container in enumerate(self._file.containers.add):
            texts.append((f"containers.add[{index}].name", container.name))
            texts.append((f"containers.add[{index}].service", container.service))
        for index, incident in enumerate(self._file.incidents):
            texts.append((f"incidents[{index}].id", incident.id))
            texts.append((f"incidents[{index}].summary", incident.summary))
        for path, text in texts:
            fault_type = _named_fault_type(text)
            if fault_type is not None:
                self.problems.append(
                    f"{path}: names the Fault type '{fault_type}', which gives the answer away"
                )

    def _check_addresses(self) -> None:
        # Unchanged Base rack addresses are valid by construction; only new or
        # changed ones are checked, each against everything already claimed.
        claimed = {
            host.address: host.name
            for host in self._hosts.values()
            if host.name not in self._address_paths
        }
        for name, path in self._address_paths.items():
            address = self._hosts[name].address
            try:
                in_range = ipaddress.ip_address(address) in ADDRESS_RANGE
            except ValueError:
                in_range = False
            if not in_range:
                self.problems.append(
                    f"{path}: '{address}' is not an address in {ADDRESS_RANGE}; "
                    "every Scenario uses documentation addresses only (ADR-0001)"
                )
            elif address in claimed:
                self.problems.append(f"{path}: '{address}' is already used by {claimed[address]}")
            else:
                claimed[address] = name

    def _check_faults(self, rack: Rack) -> None:
        known = ", ".join(sorted(KNOWN_FAULT_TYPES)) or "none"
        seen: set[Fault] = set()
        for index, fault in enumerate(self._file.faults):
            fault_type = KNOWN_FAULT_TYPES.get(fault.type)
            if fault_type is None:
                self.problems.append(
                    f"faults[{index}].type: unknown Fault type '{fault.type}'; known types: {known}"
                )
                continue
            problem = fault_type.target_problem(fault.target, rack)
            if problem is not None:
                self.problems.append(f"faults[{index}].target: {problem}")
            elif fault in seen:
                self.problems.append(
                    f"faults[{index}]: '{fault.target}' already has a Fault of type {fault.type}"
                )
            seen.add(fault)

    def _check_incidents(self) -> None:
        seen: set[str] = set()
        lab_clock = self._file.lab_clock
        history_start: datetime | None = None
        try:
            history_start = Timeline.ending_at(lab_clock).start
        except OverflowError:
            self.problems.append(
                f"lab_clock: {lab_clock.isoformat()} leaves no room for the history before it"
            )
        for index, incident in enumerate(self._file.incidents):
            path = f"incidents[{index}]"
            if incident.id in seen:
                self.problems.append(f"{path}.id: duplicate Incident id '{incident.id}'")
            seen.add(incident.id)
            if incident.fired_at > lab_clock:
                self.problems.append(
                    f"{path}.fired_at: {incident.fired_at.isoformat()} is after the Lab clock "
                    f"({lab_clock.isoformat()}); an Incident has already fired (ADR-0003)"
                )
            elif history_start is not None and incident.fired_at < history_start:
                self.problems.append(
                    f"{path}.fired_at: {incident.fired_at.isoformat()} is before the history "
                    f"begins ({history_start.isoformat()}), so no tool could look at that moment"
                )
            subject = incident.subject
            if (
                subject is not None
                and subject not in self._hosts
                and subject not in self._containers
            ):
                self.problems.append(
                    f"{path}.subject: no host or container named '{subject}' in this Scenario"
                )
