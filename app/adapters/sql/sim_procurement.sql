-- Simulated procurement system: what it executed, by idempotency key. Owner: Workflow (S3).
-- Stands in for the procurement MCP until it exists (the bundle says "procurement.execute:
-- simulated"), but survives a restart of the app, like the real system would: a key seen
-- before returns the first result and creates nothing new.
CREATE TABLE IF NOT EXISTS sg_sim_procurement_actions (
    idempotency_key TEXT PRIMARY KEY,
    approval_id     TEXT        NOT NULL,
    op              TEXT        NOT NULL,
    result          JSONB       NOT NULL,
    executed_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
