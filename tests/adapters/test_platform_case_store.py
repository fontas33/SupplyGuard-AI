"""Platform's PostgresCaseStore (app/platform) against FakeCaseStore: same answers, same errors,
same access rule, same save_card. Moved here from our own store (deleted in S3b step 1).

Needs Postgres. Runs in its OWN schema (tests/pg_schema.py): no row of the app's tables.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from pg_schema import own_schema

from app.contracts import (
    ApprovalDecision,
    ApprovalRequest,
    AuditEvent,
    CaseStore,
    Role,
    UserContext,
    can_see_case,
    payload_hash,
)
from app.fakes import FakeCaseStore, load_users, mc17_case, mc17_plan_1
from app.platform.case_store import PostgresCaseStore

pytestmark = pytest.mark.db

USERS = load_users()
CREATORS = {"CS-1": "u-pm-01", "CS-2": "u-an-01", "CS-3": "u-ro-01"}


class Clock:
    """The same time sequence for both stores, so their summaries can be compared."""

    def __init__(self) -> None:
        self.now = datetime(2026, 11, 24, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(minutes=1)
        return self.now


@pytest.fixture
def schema() -> Iterator[str]:
    """A fresh schema per test: every test starts from empty tables."""
    with own_schema("test_platform_case_store") as name:
        PostgresCaseStore().setup()
        yield name


def scenario(store: CaseStore) -> None:
    """Three cases by three users, a status change, an approval, an audit line."""
    for case_id, user_id in CREATORS.items():
        store.create_case(mc17_case(case_id, user_id), title=f"title {case_id}")
    store.set_status("CS-1", "waiting", waiting_for="approval")
    store.record_approval(
        "CS-1",
        ApprovalDecision(
            decision="approve", user_id="u-pm-01", role=Role.PROCUREMENT_MANAGER, payload_hash="h"
        ),
    )
    store.record_audit(
        AuditEvent(case_id="CS-1", actor="system", event="case_created", detail="d", at=Clock()())
    )


def card(case_id: str = "CS-1", committed: str = "0") -> ApprovalRequest:
    actions = mc17_plan_1()[0]
    return ApprovalRequest.model_validate(
        {
            "case_id": case_id,
            "option_id": "plan_1",
            "actions": [a.model_dump(mode="json") for a in actions],
            "total_cost_eur": "30378",
            "spending_cap_eur": "75000",
            "committed_eur": committed,
            "required_roles": ["procurement_manager", "finance_controller"],
            "payload_hash": payload_hash(case_id=case_id, actions=actions),
            "preview": "plan 1",
        }
    )


@pytest.mark.parametrize("user_id", sorted(USERS))
def test_list_cases_is_the_same_as_the_fake(schema: str, user_id: str) -> None:
    real, fake = PostgresCaseStore(clock=Clock()), FakeCaseStore(clock=Clock())
    scenario(real)
    scenario(fake)
    user = USERS[user_id]
    assert real.list_cases(user) == fake.list_cases(user)


@pytest.mark.parametrize("user_id", sorted(USERS))
def test_list_cases_shows_only_what_can_see_case_allows(schema: str, user_id: str) -> None:
    store = PostgresCaseStore()
    scenario(store)
    user: UserContext = USERS[user_id]
    seen = {c.case_id for c in store.list_cases(user)}
    assert seen == {cid for cid, by in CREATORS.items() if can_see_case(user, by)}


def test_errors_are_the_fakes(schema: str) -> None:
    decision = ApprovalDecision(
        decision="approve", user_id="u", role=Role.PROCUREMENT_MANAGER, payload_hash="h"
    )
    for store in (PostgresCaseStore(), FakeCaseStore()):
        store.create_case(mc17_case("CS-1", "u-pm-01"), title="t")
        with pytest.raises(ValueError, match="exists"):
            store.create_case(mc17_case("CS-1", "u-pm-01"), title="t")
        with pytest.raises(ValueError, match="unknown case"):
            store.set_status("CS-NONE", "closed")
        with pytest.raises(ValueError, match="unknown case"):
            store.record_approval("CS-NONE", decision)


def test_everything_survives_a_new_store_object(schema: str) -> None:
    """A new object = a new process: the case, approval, card and audit are still there."""
    first = PostgresCaseStore()
    scenario(first)
    first.save_card(card())
    again = PostgresCaseStore()
    assert "CS-1" in {c.case_id for c in again.list_cases(USERS["u-pm-01"])}
    assert [e.event for e in again.list_audit("CS-1")] == ["case_created"]
    status = again.approval_status(card().payload_hash)
    assert status is not None and status.card == card()


def test_save_card_first_card_of_a_hash_wins_in_both_stores(schema: str) -> None:
    """Idempotent: the graph may show the same card again (a rerun, the next role). A later
    copy with other numbers (committed EUR) never replaces the stored one."""
    first, later = card(committed="0"), card(committed="9999")
    assert first.payload_hash == later.payload_hash  # committed_eur is not in the hash
    real, fake = PostgresCaseStore(), FakeCaseStore()
    real.create_case(mc17_case("CS-1", "u-pm-01"), title="t")
    for store in (real, fake):
        store.save_card(first)
        store.save_card(later)
    status = real.approval_status(first.payload_hash)
    assert status is not None and status.card == first == fake.cards[first.payload_hash]


def test_no_saved_card_means_nothing_to_approve(schema: str) -> None:
    """What the procurement MCP sees for a card the graph never stored: None (= refuse)."""
    assert PostgresCaseStore().approval_status("0" * 64) is None
