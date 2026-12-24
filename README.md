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
```

The Desk serves the fictional Base rack (`src/ops_desk/lab/base_rack.py`) from a Simulated lab, over MCP's streamable HTTP transport. Its one tool so far is `list_hosts`, which is read-only. Point any MCP client at the URL above, for example `npx @modelcontextprotocol/inspector`.
