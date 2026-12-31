# The Desk stores Investigations as the agent reports them

After each Investigation the On-call agent sends its record to `POST /investigations`, and the Desk stores it in Postgres (ADR-0004, ADR-0005). The endpoint is plain HTTP, not an MCP tool, so every tool stays read-only (ADR-0002). The body comes from a client, so the Desk checks its shape strictly but can't check that it is true. It vouches for three things only: who reported it, from the token's user id; which Scenario it was about, from what the Desk is serving; and that the Incident is one the Desk has now, or it answers 409. It never tells the agent the Scenario, because the name can give the Fault away.

## Consequences

- **No auth, no writes.** A Desk without auth refuses every report, even on localhost with a database, because it can't tell who is asking.
- **Storage is optional.** Without `DESK_DATABASE_URL` the tools work and the endpoint answers 501, which the agent treats as normal. Only a Desk with storage advertises `investigations:write`, because AuthKit fails a login that asks for a scope it doesn't have yet.
- **The report has a version.** The two packages can't share a model (ADR-0004), so a test sends the agent's real output to the real endpoint. A change that an agent already in use would trip over needs a new version.
- **A report can be sent twice.** The agent gives each one an id and keeps it when it retries. The Desk stores one report per person and id.
- **Migrations are numbered SQL files**, applied by `desk --migrate` in one transaction behind a lock, before the new version starts. The old version is still serving then, so a migration must leave it working.
- **What the model wrote is stored, not what it thought.** Its Remarks beside its tool calls or before the Finding are kept, each with the number of its turn. If it ended with prose where the Finding should be, that is kept as a Remark too. Its thinking blocks aren't: the agent never asks for them in readable form, and nothing we found says they may be stored and shown publicly. Newer models put their longer notes in such blocks, so many turns will have no Remark.

## Considered Options

- **An MCP tool that stores the record**: rejected, because it would be the first tool that writes.
- **Letting the Desk record its own tool calls**: it would be proof, but the Desk never sees the model, tokens, cost or Finding, and MCP calls to it carry no Investigation id.
- **Anonymous writes on localhost**: rejected. Any web page open on that machine could post to it, and one more condition would stand between a public Desk and open writes.
- **Alembic**: rejected, because it brings SQLAlchemy along for three tables and no ORM.
- **A connection pool**: rejected. The Desk and Neon both scale to zero, so its connections would usually be dead when needed. The Desk connects for each report, one report at a time.
