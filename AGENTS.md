# ops-desk

An agentic ops department for your home lab.

## Workflow

- **GitHub flow.** Branch `issue/<n>-<slug>` from `main`, open a PR into `main`, squash-merge it. Never commit straight to `main` once branch protection is on.
- **CI gates every merge:** ruff, ruff format, pyright (strict), pytest, gitleaks, and the `image` job, which validates `fly.toml`, then builds, runs and calls the Docker image. Every merge to `main` deploys.
- **One GitHub milestone per phase** (Phase 1 to Phase 4). Phase work is tracked as issues under its milestone.
- **Size work to a 2-hour block,** and end each block on something that runs.
- **Keep the real rack out of the repo.** Code, docs, commits, issues and PRs use only the fictional Base rack. The public-denylist pre-commit hook reads its patterns from `~/.config/ops-desk/public-denylist`, outside the repo on purpose.
- **Read `GLOSSARY.md` and `docs/adr/` before designing.** Use the glossary's terms, and raise any conflict with an ADR instead of quietly overriding it.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on tcreight/ops-desk, using the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one root `GLOSSARY.md` plus `docs/adr/`, both created lazily. See `docs/agents/domain.md`.
