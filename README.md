# ops-desk
An agentic ops department for your home lab.

An alert fires on a fictional rack. An AI On-call agent investigates it with read-only tools and writes a Finding. **Replays** show every step of that in a browser, with no login.

**Not live yet.** The link goes here once the Desk is [deployed](#deploy-to-flyio) and has an Investigation to show. Until then, [look at the pages on your own machine](#replay-an-investigation).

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

The database tests start their own Postgres, from a wheel that `uv sync` installs, on a socket in a temporary directory. They need no root and no Docker. To use another server, set `OPS_DESK_TEST_POSTGRES`. The tests refuse one that isn't on this machine or whose database isn't named `ops_desk_throwaway`. In CI a missing database fails the tests instead of skipping them.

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
docker run --rm -p 127.0.0.1:8000:8000 -e DESK_AUTH=off ops-desk                          # the base Scenario
docker run --rm -p 127.0.0.1:8000:8000 -e DESK_AUTH=off ops-desk --scenario failing-disk  # any packaged Scenario
```

A container listens on every address, so the Desk in it doesn't start until it knows who may use it. `DESK_AUTH=off` lets in anyone who can reach it, which `127.0.0.1:` above limits to this machine.

The container is configured with environment variables, which stand in for the flags:

| Variable | Flag | Meaning |
|---|---|---|
| `DESK_SCENARIO` | `--scenario` | a packaged Scenario name, or the path of a Scenario file |
| `DESK_ALLOWED_HOSTS` | `--allowed-hosts` | comma-separated hostnames that clients reach the Desk by, besides `localhost` |
| `DESK_AUTH_ISSUER` | `--auth-issuer` | the WorkOS AuthKit domain that issues access tokens, as `https://<name>.authkit.app` |
| `DESK_PUBLIC_URL` | `--public-url` | the Desk's own address as clients see it, without `/mcp`; tokens must be issued for it |
| `DESK_ALLOWED_USERS` | `--allowed-users` | comma-separated WorkOS user ids that may use the Desk |
| `DESK_AUTH` | `--auth` | `off` serves without auth; `required` insists on it |
| `DESK_DATABASE_URL` | none, because it holds a password | the Postgres to store Investigations in |
| `DESK_LOG_LEVEL` | `--log-level` | `debug`, `info` (the default), `warning` or `error`; see [Logs](#logs) |

A request to `/mcp` under any other hostname gets `421 Invalid Host header`. That is the MCP SDK's protection against DNS rebinding, so to reach a Desk by another name, list that name rather than looking for an off switch. An entry matches exactly: add the port if the URL has one (`rack.example:8000`), or `:*` for any port.

`GET /health` answers `{"status": "ok"}` once the Desk is serving. It needs no auth and ignores the hostname.

### Auth

The Desk is an OAuth resource server (ADR-0005). It checks access tokens from WorkOS AuthKit, and stores no tokens or credentials. Auth is on once `DESK_AUTH_ISSUER`, `DESK_PUBLIC_URL` and `DESK_ALLOWED_USERS` are all set. With only some of them set, the Desk doesn't start.

`uv run desk` listens on this machine only, so it needs no auth. If other machines could reach the Desk, because of `--host` or `--allowed-hosts`, it doesn't start without auth unless `DESK_AUTH=off`. `uv run desk --check` checks the settings, says in plain text what auth would be, and stops.

| The request to `/mcp` has | Answer |
|---|---|
| no token, or one that is expired, forged, or for another issuer or audience | 401, with a link to `/.well-known/oauth-protected-resource/mcp`, which names the AuthKit domain |
| a token without the `lab:read` scope, which every tool needs | 403 `insufficient_scope` |
| a token whose user isn't in `DESK_ALLOWED_USERS` (ADR-0007) | 403, naming the user id |
| any token, while AuthKit's signing keys can't be fetched and the last ones are over 10 minutes old | 503 |
| a token signed with a key newer than the Desk's last fetch, for the up to 30 seconds until it may fetch again | 503 |

### Store Investigations

With auth on and `DESK_DATABASE_URL` set, the Desk stores what the On-call agent reports to `POST /investigations` (ADR-0008). That is an HTTP endpoint, not an MCP tool: every tool stays read-only. Without a database, the tools work the same and nothing is stored.

| The request to `/investigations` has | Answer |
|---|---|
| no valid token, or a user who isn't allowed | 401, 403 or 503, as for `/mcp` |
| a token without the `investigations:write` scope | 403 `insufficient_scope` |
| a good report | 201 with its id, or 200 if the same report was stored before |
| a report that stalls for 5 seconds, or takes over 30 to arrive | 408 |
| a report that is malformed, or too large (over 4 MB or 50,000 JSON values) | 422 or 413 |
| an Incident the Desk doesn't have, or a used report id with different content | 409 |
| a good report, but the database can't be reached | 503 |
| anything, on a Desk without auth or without a database | 501, once the token checks have passed |

`uv run desk --migrate` creates or updates the tables, and is safe to run again. The migrations are the SQL files in `src/ops_desk/desk/migrations/`. Never edit one that has been applied: add the next number. The old version keeps serving while a migration runs, so it must still work afterwards.

Any server that isn't on this machine must present a valid certificate for its hostname, whatever `sslmode` the connection string asks for.

### Replay an Investigation

Everything stored is public. Anyone can open `/replay` on the Desk, without a login, and replay each Investigation: the Incident, every tool call with its arguments and result, the agent's Remarks, the Finding and the Time to diagnose (ADR-0009).

To see the pages with something in them, without any account:

```bash
uv run python -m tests.replay_demo     # then open http://127.0.0.1:8000/replay; --port picks another port
```

It stores a few Investigations in a throwaway Postgres, through a real Desk, and serves them until Ctrl-C. **They are scripted, not live runs**, and the pages say so at the top: the tools' answers are real, and the model's side is written by hand.

| Address | Shows |
|---|---|
| `/replay` | every Investigation, newest first, 20 to a page |
| `/replay/<id>` | one Investigation; the agent prints the id when it is stored |
| `/replay/<id>/tool-calls/<n>` | the arguments and result of one tool call, as plain text, up to 100,000 characters |

- **The pages only read.** They answer GET and HEAD, and Postgres refuses any write from them.
- **They don't name the Scenario or its Fault**, only a number such as "Scenario 5". A new packaged Scenario needs one, in `src/ops_desk/desk/scenario_labels.py`. They don't say who reported an Investigation either, and show the agent's own errors only as fixed sentences.
- **A new Investigation** is on its own page at once, and usually in the list within two minutes: the Desk and the browser each keep the list for one. If the Desk can't read a new list, it shows the old one for up to ten minutes more. Only the newest 10,000 Investigations have a page. Older ones answer 404.
- **Without a database** they answer 501, and 503 while it can't be reached or too many people read at once. ADR-0009 has the limits, and what a flood can still do. The tools work either way.

To take an Investigation down, delete its row from `investigations` in Neon's SQL editor. It is gone from the pages within 30 minutes.

## Investigate an Incident

The On-call agent is a separate MCP client of the Desk (ADR-0004). Give it a Desk and an Incident, and it calls the Desk's tools until it can write a Finding. It only diagnoses: any fix is a Recommended action for a human (ADR-0002).

Start a Desk on a Scenario with an Incident, then run the agent in a second terminal:

```bash
uv run desk --scenario failing-disk
```

```bash
export ANTHROPIC_API_KEY=...            # the agent pays for its own model calls; the Desk never sees the key
uv run oncall --incident INC-1
```

| Option | Default | Meaning |
|---|---|---|
| `--desk` | `http://127.0.0.1:8000/mcp` | the Desk's MCP endpoint |
| `--incident` | the Desk's only Incident | which Incident to investigate; needed when there is more than one |
| `--new-login` | off | forget the login kept for this Desk, and log in again |
| `--model` | `claude-sonnet-5-5` | the Claude model |
| `--log-level` | `$ONCALL_LOG_LEVEL`, else `warning` | which [log lines](#logs) to write to stderr |
| `--max-tool-calls` | `30` | the most tool calls the agent may make, from 2 to 1000; reading the Incident is the first |

When the agent has used all its tool calls, it gets one last turn to write a Finding from what it has, and the output says so. Cost is worked out from the list prices in `src/ops_desk/oncall/prices.py`. For a model that isn't listed there, it is reported as unknown. It covers the model turns that finished, so a call that failed or was interrupted part way isn't in it.

The agent then reports the Investigation to the Desk, with or without a Finding, and says on stderr whether it was stored. If that takes more than 3 seconds it says so, and it gives up after 60. A Desk without storage is not an error, and if it is on this machine, such as a plain `uv run desk`, the agent doesn't mention it.

A report can be at most 4 MB. That is about 60 of the longest answers a tool gives, so the default of 30 tool calls always fits. A larger one isn't stored: the agent still prints it, says that the Desk answered 413, and exits with 3 if it has a Finding.

The exit code is 0 for a Finding, 3 for a Finding that the Desk should have stored but didn't, or didn't confirm (the Finding is still printed, and the agent says why), 1 when the Investigation ended without one (the output says why, and what it cost), and 2 when it never started, for example because the Desk can't be reached. Ctrl-C ends the Investigation without a Finding and still prints what was done; before the Incident has been read, there is nothing to print and the exit code is 130.

### Log in to a Desk

If the Desk asks for a login, the agent opens your browser. That needs a person at a terminal, on the same machine as the browser. The login is then kept for later runs in `~/.local/state/ops-desk/` (or `$XDG_STATE_HOME/ops-desk/`), in a file only you can read. It isn't encrypted, and it doesn't run out by itself, so delete the directory to log out.

To switch to another account, first log out of the old one in the browser: clear its cookies for the AuthKit domain, or AuthKit may log you straight back in. Then run the agent with `--new-login`, which forgets the login for that Desk only.

Without a person there, as in CI, put an access token in `ONCALL_DESK_TOKEN`. The agent doesn't store it, and refuses to send it to any Desk but the one it was issued for. It can't renew it either, and AuthKit's access tokens last five minutes by default.

If a login stops working during an Investigation, or the Desk starts to refuse requests, the Investigation ends without a Finding, but its record is still printed.

### Sample output

This is a live run with `claude-sonnet-5-5`, against a local Desk on the `failing-disk` Scenario. The output is unedited. The Scenario's Fault is a failing disk on `pve-3`, which is what the Finding says. Another run will choose different tool calls and words.

```text
Incident INC-1: pve-3 disk I/O latency above 200 ms (fired 2026-12-01T01:30:00+00:00, about pve-3)

# Tool calls

1. get_incident(incident_id="INC-1") [0.00 s]
2. get_incident() [0.00 s]
3. get_host(name="pve-3") [0.00 s]
4. get_metric_series(subject="pve-3", metric="disk_io_latency_ms") [0.00 s]
5. list_containers() [0.00 s]
6. get_metric_series(subject="pve-3", metric="disk_reallocated_sectors", start="2026-11-30T17:00:00Z") [0.00 s]
7. get_metric_series(subject="pve-3", metric="disk_pending_sectors", start="2026-11-30T17:00:00Z") [0.00 s]
8. get_metric_series(subject="pve-3", metric="disk_write_mib_per_s", start="2026-11-30T17:00:00Z") [0.00 s]
9. get_metric_series(subject="pve-3", metric="volume_usage_percent", start="2026-11-30T17:00:00Z") [0.00 s]
10. search_logs(subject="pve-3", start="2026-11-30T17:00:00Z") [0.00 s]

# Finding

## Diagnosis

The disk /dev/sda on pve-3 is failing. Its SMART reallocated and pending sector counts are growing, the kernel is logging read I/O errors, and latency has climbed from about 6 ms to over 300 ms. It began around 18:00–19:00Z on 2026-11-30 and is still getting worse. Write load and volume usage were flat, so this isn't a workload or capacity problem. I'm highly confident in this diagnosis. I haven't measured the effect on individual containers, but the services on pve-3 are at risk of slow I/O, read errors and data loss.

## Evidence

- pve-3 disk_io_latency_ms was steady at about 5–7 ms until 2026-11-30T18:30Z. It then rose steadily to 211.6 ms at 01:30Z, when the alert fired. It was still rising at 308.3 ms at 03:00Z.
- disk_reallocated_sectors went from 2 (flat until 18:30Z) to 3 at 19:00Z, then 86 at 03:00Z. The rate is accelerating.
- disk_pending_sectors went from 0 at 17:30Z to 1 at 18:00Z, then 33 at 03:00Z. It climbs steadily.
- smartd warnings on /dev/sda: reallocated count 2→3 at 19:00Z, 3→12 at 21:00Z, 12→29 at 23:00Z, 29→53 at 01:00Z and 53→86 at 03:00Z. Pending sectors went 4→12→19→26→33 over the same checks.
- The kernel logged repeated 'I/O error, dev sda, sector ... op READ' errors from 19:46Z onward. The latest is at 02:46Z, at many different sectors.
- disk_write_mib_per_s stayed flat at about 3–5.5 MiB/s throughout, so a change in write load doesn't explain the latency.
- volume_usage_percent was flat at 57.7–57.8%, so the volume isn't filling up.
- The other pve-3 log lines are unrelated noise: audit duplicate-record suppression, a chronyd time source that didn't answer, and a bluetooth firmware message for an adapter that isn't in use.
- pve-3 hosts the database (postgres), cache (redis), media (jellyfin) and backups (restic-server) containers. I didn't query their metrics, so I haven't confirmed the impact on them.

## Recommended actions

1. Treat /dev/sda on pve-3 as failing and replace it soon. The failure is accelerating, so act urgently.
2. Check that backups of the pve-3 data are current and restorable before anything else. This covers the postgres database and the media and restic-server data. If the restic-server repository is on the same disk, also copy it to another host.
3. Move or migrate the pve-3 workloads (postgres, redis, jellyfin, restic-server) to another host, such as pve-1 or pve-2, or to healthy storage. Do this before the disk fails completely.
4. Run a full SMART check (smartctl -a, plus a long self-test if the disk is still responsive) to confirm the drive's health. Avoid heavy reads of the disk, because they can hasten its failure.
5. After replacement, keep alerting on reallocated and pending sector counts, so that early SMART warnings like the ones from 18:00–19:00Z on 2026-11-30 get attention sooner.

# Time to diagnose

Model:         claude-sonnet-5-5
Tool calls:    10
Input tokens:  20,273 (8,756 read from cache, 11,509 written to it)
Output tokens: 1,901
Cost:          $0.0487
Wall time:     14.8 s
```

## Logs

Both commands write their logs to stderr, one JSON object per line:

```json
{"time": "2026-12-31T06:44:15.276+00:00", "level": "info", "process": "desk", "scenario": "failing-disk", "logger": "ops_desk.desk.tool_log", "event": "tool call", "tool": "get_host", "outcome": "caller_error", "seconds": 0.0007, "error_type": "NotModeledError"}
```

- **The Desk** logs each request and each tool call. A tool call's `outcome` is `ok`, `caller_error` (the caller asked for something that isn't there), `crash` or `cancelled`. A refused request (401, 403, 421 or 503) has a `reason`, such as `storage not available`. A replay page is logged by its kind (`/replay/{investigation_id}`), not by which one it was. Health checks that pass aren't logged. Every line names the Scenario, so don't show the Desk's logs to whoever is being tested on it.
- **The On-call agent** prints its record of the Investigation to stdout, as in the [sample](#sample-output), and never a log line. It logs only warnings by default, such as why an Investigation stopped without a Finding. To see each tool call, run `uv run oncall --log-level info 2>oncall.jsonl`. Its outcomes are `ok`, `tool_error`, `stopped` (the Desk went away or refused) and `interrupted`. When the agent can't start, it says so on stderr in plain text. So do the browser login and what became of the [report to the Desk](#store-investigations).
- **`trace_id`** is on every line about an Investigation, except about reporting it, while [tracing](#tracing) is on, the same on both sides. The Desk also has one on its lines about any other request.

No log line holds a token, an API key, the database's connection string, a reported Investigation, a tool's arguments or its result. Lines are built only from parts that can't hold one (`src/ops_desk/logs.py`): our own lines have a fixed list of fields, library lines have the library's fixed text without the values, and exceptions have their type and place without their text. So a `%s` in an `event` is what it should look like, and `where` says which line of code to read. At `debug`, the libraries' routine lines show too, but never their debug lines, whatever `ANTHROPIC_LOG` says.

To log a new field, add its name to `FIELDS` in that file. For an exception's text while developing, use a debugger or a test.

## Tracing

Both commands can send OpenTelemetry traces to any backend that takes OTLP over HTTP, such as Honeycomb. An Investigation is one trace, across both processes:

```text
invoke_agent oncall                  the Investigation, in the agent
├─ tools/call get_incident           a tool call, as the agent sees it
│  └─ tools/call get_incident        the same call, inside the Desk
├─ chat claude-sonnet-5-5            a model call
├─ tools/call get_metric_series
│  └─ tools/call get_metric_series
└─ chat claude-sonnet-5-5
```

Tracing is off until an endpoint is set, and then costs nothing. Set these for each command:

| Variable | Meaning |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | the backend's address, for example `https://api.honeycomb.io`; `/v1/traces` is added |
| `OTEL_EXPORTER_OTLP_HEADERS` | what the backend wants as a key, for example `x-honeycomb-team=<key>`; it's a secret |

- **What a span holds:** the tool or model name, the outcome, the type of an error, and in the agent also the tokens, the cost and the Incident's id. A cost that isn't known is left out. The Desk's spans name the Scenario, so don't show them to whoever is being tested on it. The agent's never do.
- **What it doesn't hold:** tool arguments and results, prompts, the Finding, error messages, headers and URLs. As with the logs, spans are built from a fixed list of attributes, `Attribute` in `src/ops_desk/tracing.py`. The spans that the MCP and Anthropic SDKs can make stay off, because they can hold such text.
- **Reporting to the Desk isn't in the trace.** An Investigation ends with its Finding, and storing the record comes after. The Desk's log lines about a report have a trace ID of their own.
- **Names** follow OpenTelemetry's [conventions for generative AI and MCP](https://github.com/open-telemetry/semantic-conventions-genai), which are still in development. What they don't cover starts with `ops_desk.`.
- **Who can cause a span:** only a caller of a tool, so with auth on, only an allowed user. A Desk without auth that others can reach isn't traced at all, whatever is set, because strangers could run up the bill. The Desk joins the trace a caller names, but takes only the two IDs from it.
- **If the backend is slow or down,** nothing waits for it. When a command stops, it takes at most 3 seconds to send its last spans. The Desk does so when it gets SIGTERM too, but the agent does only for a normal end, a failure or Ctrl-C. Problems with sending are in the logs.

## Deploy to Fly.io

Every merge to `main` deploys the Desk once all the CI gates pass. The `deploy` job then checks the Desk on its public URL: that it is healthy, that it refuses callers without a valid token, that its metadata leads to a working AuthKit, and that the replay pages answer. It can't call a tool there, because only a person can log in. The `image` job does call one, with auth on, against a stand-in for AuthKit.

**Not deployed yet:** the `deploy` job shows as skipped until the one-time setup below is done. After that, the MCP endpoint is `https://<app name>.fly.dev/mcp`.

The job fails before it touches Fly unless it knows who may use the Desk. Do "Turn on auth" below, or choose an open Desk with `gh variable set DESK_AUTH --body off`. An open Desk serves only a Simulated lab, read-only (ADR-0001, ADR-0002).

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

The next merge to `main` deploys. To deploy without waiting for one, run `gh workflow run CI --ref main`. It deploys the current `main` with the current settings, after the same CI gates. To pause deploys, run `gh variable delete FLY_APP`.

If the deploy succeeds but the URL doesn't resolve, the app has no public IP addresses. The first deploy allocates them, but only logs a failure to do so, and later deploys don't try again. Allocate them by hand (both are free):

```bash
fly ips allocate-v6 --app "$APP"
fly ips allocate-v4 --shared --app "$APP"
```

### Turn on auth

One-time setup in the [WorkOS dashboard](https://dashboard.workos.com), after the Fly setup above. Do every step in the same WorkOS environment. The staging one needs no card, and WorkOS asks you to use the production one for real users. No WorkOS API key is needed.

These steps follow the WorkOS docs and haven't been tried yet. Two things the docs don't confirm are marked below.

1. **Authorization → Permissions**: create a permission with the slug `lab:read`.
2. **Connect → Configuration**:
   - Turn on Dynamic Client Registration.
   - Add the Resource Indicator `https://<app name>.fly.dev/mcp`, exactly.
   - Under **MCP → Default scopes**, select **Configure**, then `lab:read`, then save.
3. Tell CI about it. The AuthKit domain looks like `<name>.authkit.app`, and should be in the dashboard's **Domains** section (not confirmed: the docs mention that section only for custom domains). Nobody is allowed in yet:

   ```bash
   gh variable set DESK_AUTH_ISSUER --body https://<name>.authkit.app
   gh secret set DESK_ALLOWED_USERS --body nobody-yet
   gh variable delete DESK_AUTH    # only if you had set it to off
   gh workflow run CI --ref main
   ```

4. When that run has deployed, start the agent. Sign up in the browser it opens:

   ```bash
   export ANTHROPIC_API_KEY=...
   uv run oncall --desk https://<app name>.fly.dev/mcp --incident INC-1
   ```

   The Desk refuses you, and the message has your user id: `user_... is not on this Desk's allowlist`. If that was the wrong account, clear the browser's cookies for the AuthKit domain and run the command again with `--new-login`.

   If AuthKit rejects the redirect address instead, that is the other unconfirmed point: the agent uses `http://127.0.0.1` with a port that varies. The docs allow that address for native clients, but don't say that any port will do.
5. In the dashboard's **Authentication** section, turn off **Sign up**. Then look in **Users** for anybody you don't know, who may have signed up while it was on, and delete them. The Desk refuses them either way. To let in someone else later, invite them from **Users → Invites**, then add their id in the same way as yours.
6. Allow yourself in, and deploy again:

   ```bash
   gh secret set DESK_ALLOWED_USERS --body user_...    # comma-separated if there are several
   gh workflow run CI --ref main
   ```

7. When that has deployed, run the command from step 4 again. It should end in a Finding.

To shut someone out, set `DESK_ALLOWED_USERS` again without their id and run `gh workflow run CI --ref main`. If they were the only user, set it to `nobody-yet`: with an empty list the deploy fails, and the Desk already running still lets them in. They are shut out once that run has deployed, not before.

### Turn on storage

One-time setup, after "Turn on auth" above. Do the steps in this order: once the Desk has a database, its clients ask for the new scope, and AuthKit fails their logins if step 1 isn't done.

These steps follow the WorkOS and Neon docs and haven't been tried yet.

1. In the WorkOS dashboard, in the same environment as before:
   - **Authorization → Permissions**: create a permission with the slug `investigations:write`.
   - **Connect → Configuration → MCP → Default scopes**: select **Configure**, add `investigations:write`, keep `lab:read`, and save.
2. In the [Neon console](https://console.neon.tech), create a project on the Free plan: Postgres 18, region **AWS US East (N. Virginia)**, which is nearest to the Desk's Fly region.
3. Select **Connect** and turn **Connection pooling** off. Copy the connection string.
4. Give it to CI, which passes it to Fly as a secret. The command asks for the value, so it doesn't end up in your shell history:

   ```bash
   gh secret set DESK_DATABASE_URL
   gh workflow run CI --ref main
   ```

   The deploy creates the tables before the new version starts. If it can't, it stops and the old version keeps running. **Then fix the secret and run CI again soon:** Fly already has the new one, and the old Desk can pick it up the next time it wakes. It would ask clients for the new scope, and answer 503 to every report. Its tools would still work. If you can't fix it soon, turn storage off as below.
5. When that has deployed, log in again to get the new scope, and run an Investigation. It should end with `stored on the Desk as Investigation ...`:

   ```bash
   export ANTHROPIC_API_KEY=...
   uv run oncall --desk https://<app name>.fly.dev/mcp --incident INC-1 --new-login
   ```

6. Open `https://<app name>.fly.dev/replay`, without logging in. The Investigation is there, for everyone. Then put the address of the best one at the top of this README, in place of "Not live yet".

To change the password, reset it in Neon and repeat step 4. To turn storage off, remove the secret in both places. The Investigations stay in Neon:

```bash
gh secret delete DESK_DATABASE_URL
fly secrets unset DESK_DATABASE_URL --app "$APP"
```

### Turn on tracing

One-time setup in [Honeycomb](https://ui.honeycomb.io), after "Turn on auth" above. These steps follow the Honeycomb docs and haven't been tried yet.

1. Open the environment menu at the top left, then **Manage Environments**, and choose an environment. Under **API Keys → Ingest**, select **Create Ingest API Key**, with **Can create services/datasets** ticked. Copy the key, which is shown only once.
2. Tell CI about it. The second line asks for the value: enter `x-honeycomb-team=<key>`.

   ```bash
   gh variable set OTEL_EXPORTER_OTLP_ENDPOINT --body https://api.honeycomb.io    # EU: https://api.eu1.honeycomb.io
   gh secret set OTEL_EXPORTER_OTLP_HEADERS
   gh workflow run CI --ref main
   ```

3. When that has deployed, run an Investigation with the same two settings. `read` keeps the key out of the shell's history; enter `x-honeycomb-team=<key>` again:

   ```bash
   export ANTHROPIC_API_KEY=...
   export OTEL_EXPORTER_OTLP_ENDPOINT=https://api.honeycomb.io
   read -rs OTEL_EXPORTER_OTLP_HEADERS && export OTEL_EXPORTER_OTLP_HEADERS
   uv run oncall --desk https://<app name>.fly.dev/mcp --incident INC-1
   ```

4. In Honeycomb, open the newest trace in the `oncall` dataset. It should have spans from both `oncall` and `desk`. The Desk sends its spans every few seconds, so they can come a little later.

To turn it off, run `gh variable delete OTEL_EXPORTER_OTLP_ENDPOINT`, then `gh workflow run CI --ref main`.

### Size and cost

`fly.toml` sets the machine size, the health check and the Scenario that is served. The idle cost target is under $10 a month (ADR-0005). The machine stops when nobody is calling, and Fly then bills only its disk, at $0.15 per GB a month. Left running all month, this size costs about $2. The first call after an idle spell waits for the machine to start.

Neon's Free plan costs nothing and has 1 GB of storage. Its compute also stops when idle, after 5 minutes, and the next report or replay page wakes it. The Desk keeps the pages it has made for a while, so that a popular link doesn't keep the database awake. The health check never touches the database, so it can't keep it awake.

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

When a Scenario loads, every host and container gets 24 hours of healthy metrics and logs, generated from the seed. A host with a GPU gets GPU metrics too. Hosts and containers also log harmless warnings and errors (`background_logs.py`), such as a held-back package. They are the same with or without a Fault, and how many varies, so no log source, level or line count proves a Fault by itself. For the same reason, every host runs a small job on a timer. Each Fault then adds its own symptoms. The Fault types are in `src/ops_desk/lab/fault_types/`:

| Fault type | Target | Symptoms |
| --- | --- | --- |
| `failing-disk` | a host | rising I/O latency and reallocated and pending sectors, kernel and smartd log lines, and slow writes in the host's containers |
| `throttled-gpu` | a host with a GPU | temperature climbing to the GPU's limit, then a falling clock, rising utilization, and driver log lines once the clock is clearly too low |
| `oom-looping-container` | a container | memory climbing to the container's own limit, a kill and a restart, over and over, with kernel and systemd log lines on its host |
| `filling-nas-volume` | a host with the `nas` role | an hourly copy job that never removes old copies: volume usage and disk writes rising in step with what the job logs, then "no space left" errors |

Each Fault type has a packaged Scenario of the same name, with one Incident. A Scenario with no Faults can still have an Incident: a false alarm. The packaged `false-alarm` Scenario alerts on three old reallocated sectors on `nas-1`, which a healthy disk may have.

To add a Fault type, implement `FaultType` (`interface.py`) and list it in `KNOWN_FAULT_TYPES`. For symptoms that worsen up to the Lab clock, use the shared `Decline` (`decline.py`). No Desk tool ever shows a Fault, its type or the Scenario's name, because only the grader may know them. Keep them out of symptom text too. A Scenario that names a Fault type in an Incident's id or summary, or in a new host, container or service name, is refused when it loads. In an Incident, describe the symptom instead.

```bash
uv run scenario render my-lab.yaml   # print the generated state as sorted JSON
```

The packaged Scenarios live in `src/ops_desk/scenarios/`, each next to its committed render (`<name>.render.json`). A test fails when a render changes, so any change to generated state shows up in review. Regenerate the render in the same PR:

```bash
uv run scenario render src/ops_desk/scenarios/base.yaml > src/ops_desk/scenarios/base.render.json
```
