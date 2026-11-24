"""CaseStore on PostgreSQL: cases, approvals and audit that survive a restart. Owner: Workflow.

S3 decision: the team had no CaseStore tables yet, and the restart demo needs them (a new
process must find the case to record the approval). Our own tables, prefix sg_, in
app/adapters/sql/case_store.sql, created on first use. If Platform brings its own CaseStore,
real_tools() changes one line.

Same behaviour as FakeCaseStore (parity test): an existing case_id or an unknown one is an
error with a hint; list_cases filters with can_see_case, the ONE access rule, in code.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_pg_connection
from app.contracts import (
    ApprovalDecision,
    AuditEvent,
    CaseStatus,
    CaseSummary,
    IncidentCase,
    UserContext,
    WaitingFor,
    can_see_case,
)

logger = logging.getLogger(__name__)

SCHEMA = Path(__file__).parent / "sql" / "case_store.sql"
_SUMMARY = "SELECT case_id, title, status, created_by, updated_at, waiting_for FROM sg_cases"


def _now() -> datetime:
    return datetime.now(UTC)


class PostgresCaseStore:
    """CaseStore (app/contracts.py). One short connection per call, like the other tools."""

    def __init__(
        self,
        connect: Callable[[], Any] = get_pg_connection,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self._connect = connect
        self._clock = clock
        self._ready = False

    def setup(self) -> None:
        """Create the tables if missing. On first use: building the store connects nothing."""
        if not self._ready:
            with self._connect() as conn:
                conn.execute(SCHEMA.read_text(encoding="utf-8"))
            self._ready = True

    def _rows(self, query: str, *params: object) -> list[dict[str, Any]]:
        from psycopg.rows import dict_row

        self.setup()
        with self._connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(query, params)
            return list(cur.fetchall()) if cur.description else []

    def create_case(self, case: IncidentCase, *, title: str) -> CaseSummary:
        """New case. An existing case_id is an error, never a silent overwrite."""
        summary = CaseSummary(
            case_id=case.case_id,
            title=title,
            status="open",
            created_by=case.created_by,
            updated_at=self._clock(),
        )
        inserted = self._rows(
            "INSERT INTO sg_cases (case_id, title, status, created_by, updated_at, incident)"
            " VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (case_id) DO NOTHING"
            " RETURNING case_id",
            summary.case_id,
            summary.title,
            summary.status,
            summary.created_by,
            summary.updated_at,
            case.model_dump_json(),
        )
        if not inserted:
            raise ValueError(f"case {case.case_id} exists: the UI must create a new case_id")
        logger.info("case store: %s created by %s", case.case_id, case.created_by)
        return summary

    def set_status(
        self, case_id: str, status: CaseStatus, *, waiting_for: WaitingFor | None = None
    ) -> None:
        """Update status (and what the case waits for). Unknown case_id = error."""
        updated = self._rows(
            "UPDATE sg_cases SET status = %s, waiting_for = %s, updated_at = %s"
            " WHERE case_id = %s RETURNING case_id",
            status,
            waiting_for,
            self._clock(),
            case_id,
        )
        if not updated:
            raise ValueError(f"unknown case {case_id}: create_case first")

    def record_approval(self, case_id: str, decision: ApprovalDecision) -> None:
        """Store user_id, role, payload_hash and decision of one approval answer."""
        if not self._rows("SELECT 1 AS found FROM sg_cases WHERE case_id = %s", case_id):
            raise ValueError(f"unknown case {case_id}: create_case first")
        self._rows(
            "INSERT INTO sg_case_approvals"
            " (case_id, user_id, role, decision, payload_hash, comment, answer)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s)",
            case_id,
            decision.user_id,
            decision.role.value,
            decision.decision,
            decision.payload_hash,
            decision.comment,
            decision.model_dump_json(),
        )

    def record_audit(self, event: AuditEvent) -> None:
        """Append one audit event."""
        self._rows(
            "INSERT INTO sg_audit_events (case_id, actor, event, payload_hash, detail, at)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            event.case_id,
            event.actor,
            event.event,
            event.payload_hash,
            event.detail,
            event.at,
        )

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        """Only the cases the user may see (can_see_case, in code: one rule), newest first."""
        rows = self._rows(f"{_SUMMARY} ORDER BY updated_at DESC, case_id")
        cases = [CaseSummary.model_validate(r) for r in rows]
        return [c for c in cases if can_see_case(user, c.created_by)]

    # --- reads for the demo and the tests (not part of the CaseStore contract) --------------

    def audit_of(self, case_id: str) -> list[AuditEvent]:
        """The audit of one case, oldest first."""
        rows = self._rows(
            "SELECT case_id, actor, event, payload_hash, detail, at FROM sg_audit_events"
            " WHERE case_id = %s ORDER BY id",
            case_id,
        )
        return [AuditEvent.model_validate(r) for r in rows]

    def approvals_of(self, case_id: str) -> list[ApprovalDecision]:
        """The approval answers of one case, in the order they came."""
        rows = self._rows(
            "SELECT answer::text AS answer FROM sg_case_approvals WHERE case_id = %s ORDER BY id",
            case_id,
        )
        return [ApprovalDecision.model_validate_json(r["answer"]) for r in rows]

    def delete_case(self, case_id: str) -> None:
        """Delete one case and its rows (demo cleanup, tests). Only that case_id."""
        self._rows("DELETE FROM sg_audit_events WHERE case_id = %s", case_id)
        self._rows("DELETE FROM sg_case_approvals WHERE case_id = %s", case_id)
        self._rows("DELETE FROM sg_cases WHERE case_id = %s", case_id)
