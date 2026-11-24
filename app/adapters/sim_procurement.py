"""The simulated procurement write, kept in Postgres so it survives a restart. Owner: Workflow.

Until the procurement MCP exists, execute() is simulated (S3 step 1). In memory (the
FakeProcurement alone) a restart would forget every idempotency key: an app that dies inside
execute would run a step twice after the restart. Here the rules of the operation (guards,
'requires', the external id) are still the FakeProcurement's, but what was executed is a row of
sg_sim_procurement_actions (app/adapters/sql/sim_procurement.sql), keyed by idempotency key.

    writer = PostgresSimulatedWriter()   # the table is created on first use (setup)
    PostgresProcurementTools(writer=writer)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.config import get_pg_connection
from app.contracts import ActionResult, ProcurementAction
from app.fakes import FakeProcurement

logger = logging.getLogger(__name__)

SCHEMA = Path(__file__).parent / "sql" / "sim_procurement.sql"
ALREADY = "Already executed; not repeated."


class PostgresSimulatedWriter:
    """ProcurementWriter: FakeProcurement rules, executed actions stored in Postgres."""

    def __init__(
        self,
        rules: FakeProcurement | None = None,
        connect: Callable[[], Any] = get_pg_connection,
    ) -> None:
        self.rules = rules or FakeProcurement()
        self._connect = connect
        self._table_ready = False

    def setup(self) -> None:
        """Create the table if it is missing. Runs on first use: building connects nothing."""
        if not self._table_ready:
            with self._connect() as conn:
                conn.execute(SCHEMA.read_text(encoding="utf-8"))
            self._table_ready = True

    def _stored(self, idempotency_key: str) -> ActionResult | None:
        self.setup()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result::text FROM sg_sim_procurement_actions WHERE idempotency_key = %s",
                (idempotency_key,),
            ).fetchone()
        return None if row is None else ActionResult.model_validate_json(row[0])

    def execute(
        self,
        action: ProcurementAction,
        *,
        approval_id: str,
        idempotency_key: str,
        approved_by: list[str],
    ) -> ActionResult:
        """Same contract as ProcurementTools.execute; a stored key returns the first result
        with already_executed=True, also after a restart (new process, new FakeProcurement)."""
        if not idempotency_key.strip():
            raise ValueError("execute without idempotency_key: use make_idempotency_key(...)")
        first = self._stored(idempotency_key)
        if first is not None:
            return first.model_copy(update={"already_executed": True, "message": ALREADY})
        result = self.rules.execute(
            action,
            approval_id=approval_id,
            idempotency_key=idempotency_key,
            approved_by=approved_by,
        )
        if not result.success:  # a refusal is not stored: a retry after a fix may succeed
            return result
        with self._connect() as conn:
            inserted = conn.execute(
                "INSERT INTO sg_sim_procurement_actions (idempotency_key, approval_id, op, result)"
                " VALUES (%s, %s, %s, %s) ON CONFLICT (idempotency_key) DO NOTHING"
                " RETURNING idempotency_key",
                (idempotency_key, approval_id, action.op, result.model_dump_json()),
            ).fetchone()
        if inserted is None:  # another process stored the same key first: its result wins
            logger.warning("simulated procurement: %s stored by another process", idempotency_key)
            stored = self._stored(idempotency_key)
            assert stored is not None  # the conflict means the row exists
            return stored.model_copy(update={"already_executed": True, "message": ALREADY})
        logger.info("simulated procurement: %s %s executed", action.op, idempotency_key)
        return result
