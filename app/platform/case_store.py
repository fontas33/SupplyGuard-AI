"""CaseStore on PostgreSQL, and the approval registry the procurement MCP checks. Owner: Platform.

Tables, created by setup() with IF NOT EXISTS (safe on every start, also on an existing volume:
db/init/ runs only on a NEW volume, so tables are never created there):

    cases           one row per case: the list behind "resume yesterday's case"
    approval_cards  every approval card shown, by payload_hash: WHAT may be executed
    approvals       every answer to a card: WHO answered, with which role (one per user and card)
    audit_events    append-only log of what happened in a case

The LangGraph checkpointer keeps the graph state. These tables keep what must be listed,
audited, and verified by the procurement MCP before any write (approval_status).

    store = PostgresCaseStore()
    store.setup()
    store.save_card(card)                       # when the card is shown
    store.record_approval(case_id, decision)    # every Approve / Reject / Request change
    store.approval_status(card.payload_hash)    # what the MCP server checks
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from app.config import get_pg_connection
from app.contracts import (
    ApprovalDecision,
    ApprovalRequest,
    AuditEvent,
    CaseStatus,
    CaseSummary,
    IncidentCase,
    Role,
    UserContext,
    WaitingFor,
    can_see_case,
)

USERS_CSV = Path(__file__).resolve().parents[2] / "support-data" / "config" / "users.csv"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id     text PRIMARY KEY,
    title       text NOT NULL,
    status      text NOT NULL,
    created_by  text NOT NULL,
    waiting_for text,
    created_at  timestamptz NOT NULL,
    updated_at  timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS approval_cards (
    payload_hash text PRIMARY KEY,
    case_id      text NOT NULL,
    card         jsonb NOT NULL,
    created_at   timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id           bigserial PRIMARY KEY,
    case_id      text NOT NULL,
    payload_hash text NOT NULL,
    user_id      text NOT NULL,
    role         text NOT NULL,
    decision     text NOT NULL,
    comment      text,
    at           timestamptz NOT NULL,
    UNIQUE (payload_hash, user_id)
);
CREATE TABLE IF NOT EXISTS audit_events (
    id           bigserial PRIMARY KEY,
    case_id      text NOT NULL,
    actor        text NOT NULL,
    event        text NOT NULL,
    payload_hash text,
    detail       text NOT NULL,
    at           timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_events_by_case ON audit_events (case_id, id);
"""


@cache
def users_by_id() -> dict[str, UserContext]:
    """config/users.csv through the shared parser: the roles the server trusts."""
    with USERS_CSV.open(newline="", encoding="utf-8") as handle:
        return {row["user_id"]: UserContext.from_users_csv(row) for row in csv.DictReader(handle)}


@dataclass(frozen=True)
class ApprovalStatus:
    """What the registry knows about one card (payload_hash)."""

    card: ApprovalRequest
    approved_by: list[str]  # user_ids whose approval counts (role checked against users.csv)
    missing_roles: list[Role]  # required roles nobody has approved yet
    rejected: bool  # someone with a real role pressed Reject

    @property
    def complete(self) -> bool:
        return not self.rejected and not self.missing_roles


class PostgresCaseStore:
    """CaseStore of app/contracts.py on PostgreSQL, plus save_card / approval_status."""

    def __init__(
        self,
        connect: Callable[[], Any] = get_pg_connection,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._connect = connect
        self._clock = clock

    @contextmanager
    def _cursor(self) -> Iterator[Any]:
        from psycopg.rows import dict_row

        with self._connect() as conn, conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
            yield cur

    def setup(self) -> None:
        """Create the tables if they do not exist yet. Call once at start (idempotent).

        The lock: CREATE ... IF NOT EXISTS is not safe when two processes run it at the same
        moment (app and mcp-procurement at the first `docker compose up`)."""
        with self._cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('supplyguard-setup'))")
            cur.execute(SCHEMA)

    # --- the CaseStore Protocol -------------------------------------------------------------

    def create_case(self, case: IncidentCase, *, title: str) -> CaseSummary:
        """New case. An existing case_id is an error, never a silent overwrite."""
        now = self._clock()
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO cases (case_id, title, status, created_by, created_at, updated_at)"
                " VALUES (%s, %s, 'open', %s, %s, %s) ON CONFLICT (case_id) DO NOTHING"
                " RETURNING *",
                (case.case_id, title, case.created_by, now, now),
            )
            row = cur.fetchone()
        if row is None:
            raise ValueError(f"case {case.case_id} exists: the UI must create a new case_id")
        return _summary(row)

    def set_status(
        self, case_id: str, status: CaseStatus, *, waiting_for: WaitingFor | None = None
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE cases SET status = %s, waiting_for = %s, updated_at = %s"
                " WHERE case_id = %s",
                (status, waiting_for, self._clock(), case_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"unknown case {case_id}: create_case first")

    def record_approval(self, case_id: str, decision: ApprovalDecision) -> None:
        """One answer per user and card: a double click is stored once, not counted twice."""
        with self._cursor() as cur:
            cur.execute("SELECT 1 FROM cases WHERE case_id = %s", (case_id,))
            if cur.fetchone() is None:
                raise ValueError(f"unknown case {case_id}: create_case first")
            cur.execute(
                "INSERT INTO approvals"
                " (case_id, payload_hash, user_id, role, decision, comment, at)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (payload_hash, user_id) DO NOTHING",
                (
                    case_id,
                    decision.payload_hash,
                    decision.user_id,
                    decision.role.value,
                    decision.decision,
                    decision.comment,
                    self._clock(),
                ),
            )

    def record_audit(self, event: AuditEvent) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO audit_events (case_id, actor, event, payload_hash, detail, at)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    event.case_id,
                    event.actor,
                    event.event,
                    event.payload_hash,
                    event.detail,
                    event.at,
                ),
            )

    def list_cases(self, user: UserContext) -> list[CaseSummary]:
        """Only the cases the user may see (the shared rule can_see_case), newest first."""
        with self._cursor() as cur:
            cur.execute("SELECT * FROM cases ORDER BY updated_at DESC, case_id")
            rows = cur.fetchall()
        return [_summary(r) for r in rows if can_see_case(user, r["created_by"])]

    # --- beyond the Protocol (proposed contract addition) -----------------------------------

    def get_case(self, case_id: str) -> CaseSummary | None:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,))
            row = cur.fetchone()
        return None if row is None else _summary(row)

    def list_audit(self, case_id: str) -> list[AuditEvent]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT case_id, actor, event, payload_hash, detail, at FROM audit_events"
                " WHERE case_id = %s ORDER BY id",
                (case_id,),
            )
            return [AuditEvent.model_validate(r) for r in cur.fetchall()]

    def save_card(self, card: ApprovalRequest) -> None:
        """Store the card when it is shown. The first card of a payload_hash wins: a later
        copy with other numbers (e.g. a lower committed_eur) can never replace it."""
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO approval_cards (payload_hash, case_id, card, created_at)"
                " VALUES (%s, %s, %s, %s) ON CONFLICT (payload_hash) DO NOTHING",
                (card.payload_hash, card.case_id, card.model_dump_json(), self._clock()),
            )

    def approval_status(self, payload_hash: str, cur: Any = None) -> ApprovalStatus | None:
        """The card and who approved it, as the procurement MCP sees it. None = no such card.

        An answer counts only if the user exists in users.csv with the role the answer claims:
        an analyst who sends role=finance_controller approves nothing.
        """
        if cur is None:
            with self._cursor() as own:
                return self.approval_status(payload_hash, own)
        cur.execute("SELECT card FROM approval_cards WHERE payload_hash = %s", (payload_hash,))
        row = cur.fetchone()
        if row is None:
            return None
        card = ApprovalRequest.model_validate(row["card"])
        cur.execute(
            "SELECT user_id, role, decision FROM approvals WHERE payload_hash = %s ORDER BY id",
            (payload_hash,),
        )
        users = users_by_id()
        real = [
            a
            for a in cur.fetchall()
            if a["user_id"] in users and users[a["user_id"]].role.value == a["role"]
        ]
        approvers = [a for a in real if a["decision"] == "approve"]
        roles = {a["role"] for a in approvers}
        return ApprovalStatus(
            card=card,
            approved_by=[a["user_id"] for a in approvers],
            missing_roles=[r for r in card.required_roles if r.value not in roles],
            rejected=any(a["decision"] == "reject" for a in real),
        )


def _summary(row: dict[str, Any]) -> CaseSummary:
    return CaseSummary(
        case_id=row["case_id"],
        title=row["title"],
        status=row["status"],
        created_by=row["created_by"],
        updated_at=row["updated_at"],
        waiting_for=row["waiting_for"],
    )
