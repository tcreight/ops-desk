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

CI (`.github/workflows/ci.yml`) runs the same gates, plus gitleaks over the full history and a build and test of the Docker image, on every PR into `main`.

The public-denylist hook reads one regex per line from `~/.config/ops-desk/public-denylist`, which lives outside the repo on purpose. Without that file the hook says it skipped and passes.

## Run the Desk

```bash
uv run desk                  # serves MCP at http://127.0.0.1:8000/mcp
uv run desk --port 9000      # --host and --port choose where it listens
uv run desk --scenario my-lab.yaml   # serve a Scenario file
uv run desk --scenario failing-disk  # or a packaged Scenario by name
```

The Desk serves one Scenario from a Simulated lab, over MCP's streamable HTTP transport. Without `--scenario` it serves the packaged `base` Scenario, which is the fictional Base rack (`src/ops_desk/lab/base_rack.py`) unchanged. Point any MCP client at the URL above, for example `npx @modelcontextprotocol/inspector`.

Every tool is read-only (ADR-0002):

| Tool | Arguments | Returns |
|---|---|---|
| `list_hosts` | none | every host in the Lab |
| `get_host` | `name` | one host |
| `list_containers` | none | every container and the host it runs on |
| `get_container` | `name` | one container |
| `get_gpu_status` | `host` | every GPU in that host: its readings and its limits |
| `get_metric_series` | `subject`, `metric`, optional `start` and `end` | one metric of one host or container over a time window |
| `search_logs` | all optional: `subject`, `text`, `start`, `end` | log lines, filtered by host or container, text and time window |
| `get_incident` | `incident_id`, needed only when there is more than one | the Incident that started the Investigation |

Asking for a host, container, metric or Incident the Scenario doesn't model, or for the GPUs or a GPU metric of a host that has none, is a tool error that says what does exist. So is an argument the tool doesn't have. A time window must fall inside the Scenario's history, which is the 24 hours up to its Lab clock. Only a log search can return an empty result, when nothing matches. The readings from `get_gpu_status` are the last sample of that host's GPU metrics, so the two tools always agree.

### In Docker

```bash
docker build -t ops-desk .
docker run --rm -p 8000:8000 ops-desk                          # the base Scenario
docker run --rm -p 8000:8000 ops-desk --scenario failing-disk  # any packaged Scenario
```

The container is configured with environment variables, which stand in for the flags:

| Variable | Flag | Meaning |
|---|---|---|
| `DESK_SCENARIO` | `--scenario` | a packaged Scenario name, or the path of a Scenario file |
| `DESK_ALLOWED_HOSTS` | `--allowed-hosts` | comma-separated hostnames that clients reach the Desk by, besides `localhost` |

A request to `/mcp` under any other hostname gets `421 Invalid Host header`. That is the MCP SDK's protection against DNS rebinding, so to reach a Desk by another name, list that name rather than looking for an off switch. An entry matches exactly: add the port if the URL has one (`rack.example:8000`), or `:*` for any port.

`GET /health` answers `{"status": "ok"}` once the Desk is serving. It needs no auth and ignores the hostname.

## Deploy to Fly.io

Every merge to `main` deploys the Desk once all the CI gates pass. The `deploy` job then calls `list_hosts` on the public URL, and fails if the answer is wrong.

**Not deployed yet:** the `deploy` job shows as skipped until the one-time setup below is done. After that, the MCP endpoint is `https://<app name>.fly.dev/mcp`. It has no auth until #10 lands, which is acceptable because it serves only a Simulated lab, read-only (ADR-0001, ADR-0002).

One-time setup, with [flyctl](https://fly.io/docs/flyctl/install/) installed and a Fly account with a payment method. Run it from this repo, and pick an app name, which must be unique across all of Fly:

```bash
APP=<app name>
fly auth login
fly apps create "$APP"
# Reaches only this app, and expires after a year: rerun this line to renew it.
fly tokens create deploy --app "$APP" --name github-actions --expiry 8760h | gh secret set FLY_API_TOKEN
# This variable switches the deploy job on, so set it last.
gh variable set FLY_APP --body "$APP"
```

The next merge to `main` deploys. To deploy without waiting for one, re-run the latest `main` run: `gh run rerun "$(gh run list --workflow CI --branch main --limit 1 --json databaseId --jq '.[0].databaseId')"`. To pause deploys, run `gh variable delete FLY_APP`.

If the deploy succeeds but the URL doesn't resolve, the app has no public IP addresses. The first deploy allocates them, but only logs a failure to do so, and later deploys don't try again. Allocate them by hand (both are free):

```bash
fly ips allocate-v6 --app "$APP"
fly ips allocate-v4 --shared --app "$APP"
```

`fly.toml` sets the machine size, the health check and the Scenario that is served. The idle cost target is under $10 a month (ADR-0005). The machine stops when nobody is calling, and Fly then bills only its disk, at $0.15 per GB a month. Left running all month, this size costs about $2. The first call after an idle spell waits for the machine to start.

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
faults:                          # optional: a Scenario may have none
  - {type: failing-disk, target: pve-3}
incidents:
  - {id: INC-1, summary: pve-3 disk I/O latency high, fired_at: 2026-12-01T02:55:00Z, subject: pve-3}
```

Host addresses must be in 198.51.100.0/24, and an fqdn is always `<name>.base.example`, so every Scenario stays fictional. A Scenario can't add or change GPUs yet, so a host it adds has none, even a `gpu-box`. A malformed file stops with the file name and the field at fault, for example `lab.yaml: hosts.add[0].cpu_cores: Input should be a valid integer`.

When a Scenario loads, every host and container gets 24 hours of healthy metrics and logs, generated from the seed. A host with a GPU gets GPU metrics too. Hosts and containers also log harmless warnings and errors (`background_logs.py`), such as a held-back package. They are the same with or without a Fault, and how many varies, so no log source, level or line count proves a Fault by itself. Each Fault then adds its own symptoms. The Fault types are in `src/ops_desk/lab/fault_types/`:

| Fault type | Target | Symptoms |
| --- | --- | --- |
| `failing-disk` | a host | rising I/O latency and reallocated and pending sectors, kernel and smartd log lines, and slow writes in the host's containers |
| `throttled-gpu` | a host with a GPU | temperature climbing to the GPU's limit, then a falling clock, rising utilization, and driver log lines once the clock is clearly too low |

A Scenario with no Faults can still have an Incident: a false alarm. The packaged `false-alarm` Scenario alerts on three old reallocated sectors on `nas-1`, which a healthy disk may have.

To add a Fault type, implement `FaultType` (`interface.py`) and list it in `KNOWN_FAULT_TYPES`. For symptoms that worsen up to the Lab clock, use the shared `Decline` (`decline.py`). No Desk tool ever shows a Fault, its type or the Scenario's name, because only the grader may know them. Keep them out of symptom text too. A Scenario that names a Fault type in an Incident's id or summary, or in a new host, container or service name, is refused when it loads. In an Incident, describe the symptom instead.

```bash
uv run scenario render my-lab.yaml   # print the generated state as sorted JSON
```

The packaged Scenarios live in `src/ops_desk/scenarios/`, each next to its committed render (`<name>.render.json`). A test fails when a render changes, so any change to generated state shows up in review. Regenerate the render in the same PR:

```bash
uv run scenario render src/ops_desk/scenarios/base.yaml > src/ops_desk/scenarios/base.render.json
```
