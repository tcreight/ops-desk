# ops-desk
An agentic ops department for your home lab.

## Develop

Needs [uv](https://docs.astral.sh/uv/). It installs Python 3.14 and every dev tool.

```bash
uv sync                      # create .venv with the dev tools
uv run pre-commit install    # gitleaks, ruff and the public-denylist guard on each commit

uv run ruff check .          # lint, including the ADR-0004 import boundary
uv run ruff format --check .
uv run pyright               # strict type check
uv run pytest
```

CI (`.github/workflows/ci.yml`) runs the same gates, plus gitleaks over the full history, on every PR into `main`.

The public-denylist hook reads one regex per line from `~/.config/ops-desk/public-denylist`, which lives outside the repo on purpose. Without that file the hook says it skipped and passes.

## Run the Desk

```bash
uv run desk                  # serves MCP at http://127.0.0.1:8000/mcp
uv run desk --port 9000      # --host and --port choose where it listens
uv run desk --scenario my-lab.yaml   # serve a chosen Scenario
```

The Desk serves one Scenario from a Simulated lab, over MCP's streamable HTTP transport. Without `--scenario` it serves the packaged `base` Scenario, which is the fictional Base rack (`src/ops_desk/lab/base_rack.py`) unchanged. Point any MCP client at the URL above, for example `npx @modelcontextprotocol/inspector`.

Every tool is read-only (ADR-0002):

| Tool | Argument | Returns |
|---|---|---|
| `list_hosts` | none | every host in the Lab |
| `get_host` | `name` | one host |
| `list_containers` | none | every container and the host it runs on |
| `get_container` | `name` | one container |
| `get_gpu_status` | `host` | every GPU in that host: its readings and its limits |

Asking for a host or container the Scenario doesn't model, or for the GPUs of a host that has none, is a tool error that lists the names that would work. It is never an empty result. So is an argument the tool doesn't have.

## Scenarios

A Scenario is a short YAML file that lists only what differs from the Base rack (ADR-0006):

```yaml
name: smaller-rack
seed: 7                          # generated history comes from this
lab_clock: 2026-12-01T03:00:00Z  # the Scenario's fixed "now"; needs a timezone
hosts:
  add:
    - {name: pve-4, role: proxmox-node, address: 198.51.100.14, cpu_cores: 16, memory_gib: 128}
  remove: [gpu-1]
  change:
    pve-2: {memory_gib: 64}
containers:
  remove: [llm, notebooks]       # a removed host's containers must go or move too; its GPUs go with it
  change:
    media: {host: pve-4}
faults: []                       # none is valid
incidents:
  - {id: INC-1, summary: pve-2 memory pressure, fired_at: 2026-12-01T02:55:00Z, subject: pve-2}
```

Host addresses must be in 198.51.100.0/24, and an fqdn is always `<name>.base.example`, so every Scenario stays fictional. A Scenario can't add or change GPUs yet, so a host it adds has none, even a `gpu-box`. A malformed file stops with the file name and the field at fault, for example `lab.yaml: hosts.add[0].cpu_cores: Input should be a valid integer`.

```bash
uv run scenario render my-lab.yaml   # print the generated state as sorted JSON
```

The packaged Scenarios live in `src/ops_desk/scenarios/`, each next to its committed render (`<name>.render.json`). A test fails when a render changes, so any change to generated state shows up in review. Regenerate the render in the same PR:

```bash
uv run scenario render src/ops_desk/scenarios/base.yaml > src/ops_desk/scenarios/base.render.json
```
