"""PostgresCaseStore against FakeCaseStore: same answers, same errors, same access rule.
Needs Postgres; only our own case ids are deleted (shared database, rule 99)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from app.adapters.case_store import PostgresCaseStore
from app.contracts import (
    ApprovalDecision,
    AuditEvent,
    CaseStore,
    Role,
    UserContext,
    can_see_case,
)
from app.fakes import FakeCaseStore, load_users, mc17_case

pytestmark = pytest.mark.db

USERS = load_users()


class Clock:
    """The same time sequence for both stores, so their summaries can be compared."""

    def __init__(self) -> None:
        self.now = datetime(2026, 11, 24, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(minutes=1)
        return self.now


@pytest.fixture
def ids() -> Iterator[list[str]]:
    prefix = f"S3-CS-{uuid.uuid4().hex[:6]}"
    made = [f"{prefix}-{n}" for n in range(3)]
    yield made
    store = PostgresCaseStore()
    for case_id in made:
        store.delete_case(case_id)


def scenario(store: CaseStore, ids: list[str]) -> None:
    """Three cases by three users, a status change, an approval, audit lines."""
    for case_id, user_id in zip(ids, ["u-pm-01", "u-an-01", "u-ro-01"], strict=True):
        store.create_case(mc17_case(case_id, user_id), title=f"title {case_id}")
    store.set_status(ids[0], "waiting", waiting_for="approval")
    store.record_approval(
        ids[0],
        ApprovalDecision(
            decision="approve", user_id="u-pm-01", role=Role.PROCUREMENT_MANAGER, payload_hash="h"
        ),
    )
    store.record_audit(
        AuditEvent(case_id=ids[0], actor="system", event="case_created", detail="d", at=Clock()())
    )


def ours(cases: list[Any], ids: list[str]) -> list[Any]:
    return [c for c in cases if c.case_id in ids]  # the shared database has other cases too


@pytest.mark.parametrize("user_id", sorted(USERS))
def test_list_cases_is_the_same_as_the_fake(ids: list[str], user_id: str) -> None:
    real, fake = PostgresCaseStore(clock=Clock()), FakeCaseStore(clock=Clock())
    scenario(real, ids)
    scenario(fake, ids)
    user = USERS[user_id]
    assert ours(real.list_cases(user), ids) == fake.list_cases(user)


@pytest.mark.parametrize("user_id", sorted(USERS))
def test_list_cases_shows_only_what_can_see_case_allows(ids: list[str], user_id: str) -> None:
    store = PostgresCaseStore()
    scenario(store, ids)
    user: UserContext = USERS[user_id]
    seen = {c.case_id for c in ours(store.list_cases(user), ids)}
    creators = dict(zip(ids, ["u-pm-01", "u-an-01", "u-ro-01"], strict=True))
    assert seen == {cid for cid, by in creators.items() if can_see_case(user, by)}


def test_errors_are_the_fakes(ids: list[str]) -> None:
    store = PostgresCaseStore()
    store.create_case(mc17_case(ids[0], "u-pm-01"), title="t")
    with pytest.raises(ValueError, match="exists"):
        store.create_case(mc17_case(ids[0], "u-pm-01"), title="t")
    with pytest.raises(ValueError, match="unknown case"):
        store.set_status(ids[1], "closed")
    decision = ApprovalDecision(
        decision="approve", user_id="u", role=Role.PROCUREMENT_MANAGER, payload_hash="h"
    )
    with pytest.raises(ValueError, match="unknown case"):
        store.record_approval(ids[1], decision)


def test_everything_survives_a_new_store_object(ids: list[str]) -> None:
    """A new object = a new process: the case, approval and audit are still there."""
    scenario(PostgresCaseStore(), ids)
    again = PostgresCaseStore()
    assert ids[0] in {c.case_id for c in again.list_cases(USERS["u-pm-01"])}
    assert [a.user_id for a in again.approvals_of(ids[0])] == ["u-pm-01"]
    assert [e.event for e in again.audit_of(ids[0])] == ["case_created"]
