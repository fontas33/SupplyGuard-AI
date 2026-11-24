-- CaseStore tables (app/contracts.py section 9). Owner: Workflow (S3, until Platform has its
-- own: then real_tools() changes one line). Prefix sg_ so they never clash with the team's.
-- The checkpointer keeps the graph state; these keep what is listed and audited.
CREATE TABLE IF NOT EXISTS sg_cases (
    case_id     TEXT PRIMARY KEY,
    title       TEXT        NOT NULL,
    status      TEXT        NOT NULL,
    created_by  TEXT        NOT NULL,
    waiting_for TEXT,
    updated_at  TIMESTAMPTZ NOT NULL,
    incident    JSONB       NOT NULL  -- the IncidentCase as created (model_dump_json)
);
CREATE INDEX IF NOT EXISTS sg_cases_created_by ON sg_cases (created_by);

CREATE TABLE IF NOT EXISTS sg_case_approvals (
    id           BIGSERIAL PRIMARY KEY,
    case_id      TEXT        NOT NULL REFERENCES sg_cases (case_id),
    user_id      TEXT        NOT NULL,
    role         TEXT        NOT NULL,
    decision     TEXT        NOT NULL,
    payload_hash TEXT        NOT NULL,
    comment      TEXT,
    answer       JSONB       NOT NULL,  -- the whole ApprovalDecision (with any plan change)
    recorded_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS sg_case_approvals_case ON sg_case_approvals (case_id);

-- No foreign key on purpose: an audit line is never lost because of a missing case row.
CREATE TABLE IF NOT EXISTS sg_audit_events (
    id           BIGSERIAL PRIMARY KEY,
    case_id      TEXT        NOT NULL,
    actor        TEXT        NOT NULL,
    event        TEXT        NOT NULL,
    payload_hash TEXT,
    detail       TEXT        NOT NULL,
    at           TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS sg_audit_events_case ON sg_audit_events (case_id);
