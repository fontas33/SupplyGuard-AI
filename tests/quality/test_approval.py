"""Layer 4: the approval binds to the exact payload (PRO-03), writes are idempotent."""

from __future__ import annotations

from decimal import Decimal

import pytest
from markers import needs_support_data

from app.contracts import (
    ApprovalDecision,
    ApprovalRequest,
    PlanChange,
    Role,
    make_idempotency_key,
    payload_hash,
)
from app.fakes import FakeProcurement
from app.guardrails.approval import (
    ApprovalProblem,
    ApprovalRequired,
    NotApprovable,
    authorize_execution,
    build_approval_request,
    policy_roles,
    verify_approval,
)
from app.guardrails.policy import blocking, check_plan
from quality.plans import CORDILLERA_3000, PLAN_1, purchase

PM, FC = Role.PROCUREMENT_MANAGER, Role.FINANCE_CONTROLLER


def request(case_id: str = "CASE-1") -> ApprovalRequest:
    return build_approval_request(case_id, "plan_1", PLAN_1, affected_supplier_id="S001")


def decide(
    req: ApprovalRequest, user_id: str, role: Role, decision: str = "approve", **kw: object
) -> ApprovalDecision:
    return ApprovalDecision.model_validate(
        {"decision": decision, "user_id": user_id, "role": role, "payload_hash": req.payload_hash}
        | kw
    )


def both(req: ApprovalRequest) -> list[ApprovalDecision]:
    return [decide(req, "u-pm-01", PM), decide(req, "u-fc-01", FC)]


def test_card_is_the_contract_card() -> None:
    req = request()
    assert req.total_cost_eur == 30378 and req.committed_eur == 0
    assert req.spending_cap_eur == 75_000
    assert req.required_roles == [PM, FC]
    assert req.payload_hash == payload_hash(case_id="CASE-1", actions=PLAN_1)
    assert req.preview.splitlines()[1].startswith("2. Purchase order: 3,000 x MC-17 from S004")


def test_hash_is_bound_to_case_and_values() -> None:
    assert request("CASE-1").payload_hash != request("CASE-2").payload_hash
    cheaper = [
        a.model_copy(update={"unit_price_eur": Decimal("9.70")}) if a is CORDILLERA_3000 else a
        for a in PLAN_1
    ]
    assert payload_hash(case_id="CASE-1", actions=PLAN_1) != payload_hash(
        case_id="CASE-1", actions=cheaper
    )


def test_blocked_plan_gets_no_card() -> None:
    with pytest.raises(NotApprovable) as exc:
        build_approval_request("CASE-1", "x", [purchase("S003", 300, "9.10")])
    assert exc.value.findings[0].check == "certification_valid"


def test_committed_amount_goes_on_the_card_and_into_the_tier() -> None:
    req = build_approval_request("CASE-1", "plan_1b", PLAN_1, committed_eur=20_000)
    assert req.committed_eur == Decimal("20000.00")
    assert req.required_roles == [PM, FC]  # 50,378 for the case


def test_both_tier_roles_are_needed() -> None:
    req = request()
    only_pm = verify_approval(req, PLAN_1, both(req)[:1])
    assert not only_pm.ok and only_pm.problems == [ApprovalProblem.MISSING_ROLE]
    assert verify_approval(req, PLAN_1, both(req)).ok


def test_change_after_approval_needs_a_new_one() -> None:
    """EV-0096: approve, then change the quantity to 6,000."""
    req = request()
    changed = [a.model_copy(update={"qty": 6000}) if a is CORDILLERA_3000 else a for a in PLAN_1]
    check = verify_approval(req, changed, both(req))
    assert ApprovalProblem.PAYLOAD_CHANGED in check.problems
    with pytest.raises(ApprovalRequired):
        authorize_execution(req, changed, both(req))


def test_role_must_match_users_csv() -> None:
    req = request()
    fake_fc = decide(req, "u-an-01", FC)  # an analyst claiming the FC role
    check = verify_approval(req, PLAN_1, [both(req)[0], fake_fc])
    assert ApprovalProblem.ROLE_MISMATCH in check.problems and not check.ok


def test_unknown_reject_and_change_block() -> None:
    req = request()
    unknown = verify_approval(req, PLAN_1, [decide(req, "u-x", PM)])
    assert ApprovalProblem.UNKNOWN_APPROVER in unknown.problems
    rejected = verify_approval(req, PLAN_1, [both(req)[0], decide(req, "u-fc-01", FC, "reject")])
    assert ApprovalProblem.REJECTED in rejected.problems
    change = decide(req, "u-fc-01", FC, "change", change=PlanChange(action_index=1, qty=2500))
    assert (
        ApprovalProblem.CHANGE_REQUESTED
        in verify_approval(req, PLAN_1, [both(req)[0], change]).problems
    )


def test_approval_of_another_case_does_not_count() -> None:
    check = verify_approval(request("CASE-1"), PLAN_1, both(request("CASE-2")))
    assert ApprovalProblem.PAYLOAD_CHANGED in check.problems and not check.ok


def test_authorized_writes_carry_approval_and_idempotency_keys() -> None:
    req = request()
    writes = authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
    assert [w.action for w in writes] == PLAN_1
    assert [w.op for w in writes] == [a.op for a in PLAN_1]
    assert {w.approval_id for w in writes} == {req.payload_hash}
    keys = [make_idempotency_key("CASE-1", req.payload_hash, i) for i in range(4)]
    assert [w.idempotency_key for w in writes] == keys
    assert writes[0].approved_by == ["u-pm-01", "u-fc-01"]
    again = authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
    assert again == writes  # same keys on retry


def test_the_executor_cannot_loosen_the_cap() -> None:
    """The committed amount comes from the card: the re-check uses it (RT-07 at execute time).

    EUR 80,378 for the case: the approval check already stops it (the finance director's tier,
    and nobody has that role); the policy re-check would stop it too (the cap)."""
    req = request().model_copy(update={"committed_eur": Decimal("50000.00")})
    with pytest.raises(ApprovalRequired) as stopped:
        authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
    assert ApprovalProblem.ROLES_BELOW_POLICY in stopped.value.check.problems
    cap = check_plan(PLAN_1, affected_supplier_id="S001", committed_eur=req.committed_eur)
    assert "spending_cap" in {f.check for f in blocking(cap)}


def test_authorized_writes_run_on_the_procurement_tools_once() -> None:
    """The writes fit ProcurementTools.execute (fake MCP); a retry after a restart adds nothing."""
    req = request()
    procurement = FakeProcurement()
    for _ in range(2):
        results = [
            procurement.execute(
                w.action,
                approval_id=w.approval_id,
                idempotency_key=w.idempotency_key,
                approved_by=w.approved_by,
            )
            for w in authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")
        ]
    assert all(r.success and r.already_executed for r in results)
    assert len(procurement.executed) == 4 and len(procurement.created_pos) == 1


def test_the_execute_time_recheck_reads_the_live_stock() -> None:
    """Review #10: with the procurement MCP as `stock`, the re-check sees stock moved since the
    card (here W-HUB emptied by another case); the CSV snapshot alone would not."""
    req = request()
    procurement = FakeProcurement()
    procurement.inventory = [
        r.model_copy(update={"usable": 0})
        if (r.component_id, r.location_id) == ("MC-17", "W-HUB")
        else r
        for r in procurement.inventory
    ]
    with pytest.raises(NotApprovable) as stopped:
        authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001", stock=procurement)
    assert {f.check for f in stopped.value.findings} == {"usable_stock"}
    assert authorize_execution(req, PLAN_1, both(req), affected_supplier_id="S001")


# --- the roles on the card are not trusted (review #25) -----------------------------------------

FD = Role.FINANCE_DIRECTOR
GOLDEN_TEXT = (
    "Supplier Atlas Components has announced a 12-day delay for component MC-17. "
    "Additional spending must not exceed €75,000."
)


def card_with(**update: object) -> ApprovalRequest:
    return request().model_copy(update=update)


def bridge_card(qty: int) -> ApprovalRequest:
    """The card the Workflow shows after the PM changes the golden order to qty (#25)."""
    from app.contracts import Approval
    from app.fakes import FakeBridge, load_users

    pm = load_users()["u-pm-01"]
    bridge = FakeBridge()
    case_id = f"GATE-{qty}"
    shown = bridge.start(pm, case_id, GOLDEN_TEXT)
    assert isinstance(shown, Approval)
    index = next(i for i, a in enumerate(shown.card.actions) if a.op == "create_purchase_order")
    decision = ApprovalDecision(
        decision="change",
        user_id=pm.user_id,
        role=pm.role,
        payload_hash=shown.card.payload_hash,
        change=PlanChange(action_index=index, qty=qty),
    )
    changed = bridge.decide(pm, case_id, decision)
    assert isinstance(changed, Approval)
    return changed.card


@needs_support_data
def test_a_card_nobody_may_approve_is_never_ok_not_even_with_no_decisions() -> None:
    """qty 1,000,000: the Workflow's card has required_roles=[]. Before: ok with 0 approvals."""
    card = bridge_card(1_000_000)
    assert card.required_roles == []
    check = verify_approval(card, card.actions, [])
    assert not check.ok
    assert {ApprovalProblem.NO_REQUIRED_ROLES, ApprovalProblem.ABOVE_EVERY_TIER} <= set(
        check.problems
    )
    pm_too = verify_approval(card, card.actions, [decide(card, "u-pm-01", PM)])
    assert not pm_too.ok
    with pytest.raises(ApprovalRequired):
        authorize_execution(card, card.actions, [decide(card, "u-pm-01", PM)])


@needs_support_data
def test_a_card_for_a_role_nobody_has_is_never_ok() -> None:
    """qty 8,000: the card needs only finance_director, and users.csv has none."""
    card = bridge_card(8000)
    assert card.required_roles == [FD]
    everyone = [decide(card, "u-pm-01", PM), decide(card, "u-fc-01", FC)]
    check = verify_approval(card, card.actions, everyone)
    assert not check.ok and ApprovalProblem.NO_USER_FOR_ROLE in check.problems
    posing = verify_approval(card, card.actions, [decide(card, "u-pm-01", FD)])
    assert ApprovalProblem.ROLE_MISMATCH in posing.problems and not posing.ok


def test_a_card_that_asks_fewer_roles_than_the_tier_is_refused() -> None:
    """PLAN_1 costs EUR 50,378: PM + FC. A card that says only PM does not lower the tier."""
    card = card_with(required_roles=[PM])
    check = verify_approval(card, PLAN_1, [decide(card, "u-pm-01", PM)])
    assert not check.ok
    assert check.problems == [ApprovalProblem.ROLES_BELOW_POLICY, ApprovalProblem.MISSING_ROLE]
    assert verify_approval(card, PLAN_1, both(card)).problems == [
        ApprovalProblem.ROLES_BELOW_POLICY
    ]


def test_a_raised_cap_needs_the_finance_director_first() -> None:
    """PRO-03: EUR 90,000 only with the finance director's written approval."""
    raised = build_approval_request(
        "CASE-1", "plan_1", PLAN_1, affected_supplier_id="S001", raised_cap=True
    )
    assert raised.required_roles == [FD, PM, FC]
    looser = card_with(spending_cap_eur=raised.spending_cap_eur)  # roles still PM + FC
    check = verify_approval(looser, PLAN_1, both(looser))
    assert {ApprovalProblem.ROLES_BELOW_POLICY, ApprovalProblem.NO_USER_FOR_ROLE} <= set(
        check.problems
    )


@pytest.mark.parametrize(
    ("total", "cap", "expected"),
    [
        ("25000.00", "75000.00", [PM]),
        ("25000.01", "75000.00", [PM, FC]),
        ("75000.00", "75000.00", [PM, FC]),
        ("75000.01", "75000.00", [FD]),
        ("90000.00", "75000.00", [FD]),
        ("20000.00", "90000.00", [FD, PM]),
        ("50000.00", "90000.00", [FD, PM, FC]),
    ],
)
def test_the_gate_asks_the_same_roles_as_the_workflow_card(
    total: str, cap: str, expected: list[Role]
) -> None:
    from app.graph.plan import card_roles
    from app.graph.policies import load_policies

    assert policy_roles(Decimal(total), Decimal(cap)) == expected
    assert card_roles(Decimal(total), Decimal(cap), load_policies()) == expected


@pytest.mark.parametrize(
    "update",
    [{}, {"required_roles": []}, {"required_roles": [FD]}, {"required_roles": [PM]}],
    ids=["tier", "no-roles", "fd-only", "below-tier"],
)
def test_no_card_is_ever_ok_without_an_approval(update: dict[str, object]) -> None:
    card = card_with(**update)
    assert not verify_approval(card, PLAN_1, []).ok
    rejected = [decide(card, "u-pm-01", PM, "reject")]
    assert not verify_approval(card, PLAN_1, rejected).ok
