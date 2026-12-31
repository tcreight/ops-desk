-- Investigations as the On-call agent reported them (GLOSSARY.md, ADR-0008).

CREATE TABLE investigations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    reported_at timestamptz NOT NULL DEFAULT now(),
    -- The WorkOS user id from the token. For the maintainer, not for a public page.
    reported_by text NOT NULL,
    -- Chosen by the agent. A retried report has the same one, and the same hash.
    report_id uuid NOT NULL,
    report_sha256 bytea NOT NULL,

    -- Filled in by the Desk. The name can give the Fault away.
    scenario text NOT NULL,
    incident_id text NOT NULL,
    incident_summary text NOT NULL,
    incident_fired_at timestamptz NOT NULL,
    incident_subject text,

    model text NOT NULL,
    max_tool_calls integer NOT NULL,

    -- Time to diagnose. The number of tool calls is the number of rows in tool_calls.
    uncached_input_tokens bigint NOT NULL,
    cache_write_tokens bigint NOT NULL,
    cache_read_tokens bigint NOT NULL,
    output_tokens bigint NOT NULL,
    -- NULL means the price isn't known. Zero means it cost nothing.
    cost_usd numeric,
    wall_seconds double precision NOT NULL,

    -- The Finding, or why there is none.
    diagnosis text,
    evidence text[],
    recommended_actions text[],
    failure text,

    UNIQUE (reported_by, report_id),
    CONSTRAINT ends_in_a_finding_or_a_failure CHECK (
        (failure IS NULL AND num_nulls(diagnosis, evidence, recommended_actions) = 0)
        OR (failure IS NOT NULL AND num_nonnulls(diagnosis, evidence, recommended_actions) = 0)
    )
);

CREATE TABLE tool_calls (
    investigation_id uuid NOT NULL REFERENCES investigations (id) ON DELETE CASCADE,
    -- From 1, in the order the agent made them.
    position integer NOT NULL,
    -- Which of the model's turns asked for it. 0 is the agent's own first call.
    turn integer NOT NULL,
    name text NOT NULL,
    arguments jsonb NOT NULL,
    -- The exact text the model was given.
    result text NOT NULL,
    is_error boolean NOT NULL,
    seconds double precision NOT NULL,
    PRIMARY KEY (investigation_id, position)
);

-- What the model wrote beside a turn's tool calls, or before the Finding. Many turns
-- have none. Join on turn to put each one before its tool calls.
CREATE TABLE remarks (
    investigation_id uuid NOT NULL REFERENCES investigations (id) ON DELETE CASCADE,
    turn integer NOT NULL,
    text text NOT NULL,
    PRIMARY KEY (investigation_id, turn)
);
