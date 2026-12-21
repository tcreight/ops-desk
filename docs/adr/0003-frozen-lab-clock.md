# Scenarios have a frozen Lab clock

A Scenario is a fixed moment with history behind it, not a timeline that moves while the On-call agent works. Every tool call in a Scenario returns the same answer every time, which the eval suite needs to grade Findings reproducibly. The cost is that detection speed can't be measured: the Incident has already fired when the agent starts, so detection belongs to monitoring, not the agent. Time to diagnose is measured instead, on the Investigation's own clock (tool calls, tokens, cost, wall time).

## Considered Options

- **Moving time** (the Lab changes in real time during an Investigation): rejected, because results would vary from run to run and evals couldn't gate a PR.
- **Stepped clock** (each tool call advances the Lab clock by a fixed amount): deterministic and would allow measuring simulated detection, but every tool must answer "as of time T" and grading depends on when the agent looked. Deferred to the stretch list.
