# ops-desk

An on-call engineer for a homelab rack: an agent that investigates alerts against a lab and writes up what it found.

## Language

### The system

**Desk**:
The service that exposes the lab to agents as a set of read-only tools, and stores the Investigations reported to it.
_Avoid_: server, backend, API

**On-call agent**:
The agent this project owns and evaluates: a fixed prompt and model that uses the Desk's tools to investigate Incidents.
_Avoid_: bot, assistant, the AI

### The lab

**Lab**:
The rack of machines, containers and GPUs the Desk reports on. In public, always a Simulated lab.
_Avoid_: homelab, cluster, environment

**Simulated lab**:
A Lab whose state comes entirely from a Scenario rather than real hardware.
_Avoid_: mock, fake lab, demo mode

**Scenario**:
A fixed, reproducible state of a Simulated lab: its machines, containers, GPUs and logs at one moment.
_Avoid_: fixture, test case, world

**Fault**:
A root cause planted in a Scenario, hidden from the On-call agent and known only to whoever grades the Finding. A Scenario may have none.
_Avoid_: bug, failure, problem, ground truth

**Fault type**:
A reusable kind of Fault, such as a failing disk or a thermally throttled GPU, that knows which symptoms it leaves in a Scenario's history.
_Avoid_: fault template, failure mode

**Base rack**:
The one fictional rack every Scenario starts from. Scenarios change only what they need.
_Avoid_: default lab, topology

**Lab clock**:
The fixed "now" of a Scenario. It never moves during an Investigation; the Scenario's history runs up to it.
_Avoid_: sim time, current time

### Investigation

**Incident**:
A symptom of a Fault (or a false alarm) that starts an Investigation. A free-form question is treated as an Incident with no alert.
_Avoid_: page, ticket, issue, event

**Investigation**:
One run of the On-call agent on one Incident: every tool call it made, its Remarks, what it cost, how long it took, and the Finding it produced.
_Avoid_: run, session, trace, conversation

**Remark**:
What the On-call agent wrote beside its tool calls, before its Finding, or as its last words where a Finding should have been. Many turns have none, and it is never the model's hidden thinking.
_Avoid_: thought, reasoning, comment, note

**Time to diagnose**:
How long an Investigation took from Incident to Finding, counted in tool calls, tokens, cost and wall-clock time.
_Avoid_: MTTR, latency, time to resolution

**Finding**:
The On-call agent's written diagnosis of an Incident, including any Recommended actions.
_Avoid_: answer, report, result, resolution

**Recommended action**:
A step the On-call agent suggests a human take. The agent never performs it.
_Avoid_: remediation, fix, action
