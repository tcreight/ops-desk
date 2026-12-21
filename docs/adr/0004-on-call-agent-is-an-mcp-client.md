# The On-call agent is a separate MCP client of the Desk

The On-call agent is its own Python package and CLI that reaches the Desk over remote MCP with an OAuth token, the same way any outside client does. It does not run inside the Desk. This keeps the Desk a pure resource server, proves the Desk works for clients other than our own, and lets the eval harness drive the same agent code against a local Desk in CI. The agent reports each Investigation back to the Desk, which owns all storage.

## Consequences

- The agent package must never import the Desk or the Simulated lab. A lint rule enforces this, so the only way the agent can reach the Lab is over MCP.
- The Desk never calls a model and holds no model API key. Whoever runs the agent pays for its model calls, and the Desk's running cost is hosting only.
