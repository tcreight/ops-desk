# The On-call agent diagnoses; it never acts

Every Desk tool is read-only through Phases 1 to 3. The On-call agent puts any fix in its Finding as a Recommended action for a human to take. We chose this over letting the agent restart containers or drain nodes because acting would need approval gates, undo and an eval story for side effects, none of which serve the three gaps this project exists to close. Letting the agent act is a stretch goal after Phase 4 and would need a new ADR.
