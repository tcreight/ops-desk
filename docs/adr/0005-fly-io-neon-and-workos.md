# Host on Fly.io and Neon, with WorkOS AuthKit as the identity provider

The Desk runs as a Docker image on Fly.io, its Postgres is on Neon, and logins and tokens come from WorkOS AuthKit. The Desk is only an OAuth resource server: it checks JWTs and never stores credentials. We picked these for idle cost (target under $10 a month) and for what they give the later phases. Neon has pgvector for runbook search and a branch per PR for throwaway eval databases. AuthKit supports MCP's dynamic client registration without custom work.

## Considered Options

- **Cloud Run with Cloud SQL**: rejected because Cloud SQL never scales to zero, so it costs money even when nobody uses it.
- **Self-hosting on the rack behind a tunnel**: rejected because it puts a public service on the real rack's network (see ADR-0001).
- **Writing our own authorization server**: rejected as a multi-week detour that reviewers read as a risk, not a skill.
