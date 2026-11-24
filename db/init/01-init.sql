-- Runs automatically ONCE, when the postgres volume is empty. Owner: Platform.
-- To re-run: docker compose down -v && docker compose up

CREATE EXTENSION IF NOT EXISTS vector;

-- Everything else is created by the code that owns it, so the schema lives next to it:
--   LangGraph checkpoint tables      -> PostgresSaver.setup()            (Workflow, app/config.py)
--   operational tables (support-data/structured/*.csv) -> the loading script (Knowledge)
--   document / memory embeddings     -> the ingestion script            (Knowledge)
--   approvals, audit events, simulated purchase orders -> agreed in app/contracts.py
