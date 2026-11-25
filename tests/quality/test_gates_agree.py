"""The same plans through both gates: the Workflow challenge and the last gate before a write.

app/domain/checks.option_findings runs first (it picks and rejects options); policy.check_plan runs
again on the approval card and at execution. The last gate must never be looser than the first
(review #10): on the plans below both reach the same verdict with the same blocking checks, and on
the STRICTER plans only the last gate blocks, for a reason written next to each plan.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from domain.mc17_data import mc17, mc17_context

from app.contracts import (
    ChallengeFinding,
    CreatePO,
    ExpeditePO,
    ProcurementAction,
    RecoveryOption,
    Strategy,
)
from app.domain.checks import option_findings
from app.guardrails.policy import check_plan, plan_cost_eur
from quality.plans import CORDILLERA_3000, PLAN_1, PLAN_2, purchase, transfer

ATLAS_DAY = 19  # the delayed Atlas delivery lands on day 19 (mc17().delayed_day)
# The last gate names the cause of a stock block more precisely: same block, finer code.
SAME_CHECK = {"quarantined_stock": "usable_stock"}
# Option-level notes of the challenge (they need the shortfall or the option's evidence list).
OPTION_ONLY = {"single_source_capacity", "has_evidence"}


def challenge(actions: list[ProcurementAction]) -> list[ChallengeFinding]:
    option = RecoveryOption(
        option_id="test",
        strategies=[Strategy.C_ALTERNATE],
        actions=actions,
        recovery_cost_eur=plan_cost_eur(actions),
        cost_breakdown={},
        uncovered_units=0,
        feasible=True,
        evidence_ids=["structured/supplier_components.csv"],
    )
    return option_findings(option, mc17().offers, mc17_context())


def last_gate(actions: list[ProcurementAction]) -> list[ChallengeFinding]:
    return check_plan(actions, affected_supplier_id="S001", delayed_arrival_day=ATLAS_DAY)


def checks(found: list[ChallengeFinding], severity: str) -> set[str]:
    return {SAME_CHECK.get(f.check, f.check) for f in found if f.severity == severity}


AGREE: dict[str, list[ProcurementAction]] = {
    "plan_1": PLAN_1,
    "plan_2_delta_shares_upstream": PLAN_2,
    "helios_1500_arrives_day_21": [purchase("S002", 1500, "7.20")],
    "helios_whole_shortfall": [purchase("S002", 5350, "7.20")],
    "borealis_uncertified": [purchase("S003", 3000, "9.10")],
    "cordillera_over_capacity_and_cap": [purchase("S004", 9000, "9.80")],
    "cordillera_below_moq": [purchase("S004", 100, "9.80")],
    "cordillera_before_lead_time": [purchase("S004", 3000, "9.80", delivery=date(2026, 10, 25))],
    "cordillera_other_price": [purchase("S004", 3000, "9.00")],
    "unknown_supplier": [purchase("S999", 1000, "9.00")],
    "two_transfers_from_hub": [transfer(500, "W-HUB", "W-KAT"), transfer(500, "W-HUB", "W-LYO")],
    "transfer_into_quarantine": [transfer(1000, "W-KAT", "W-LYO")],
    "over_the_cap": [purchase("S004", 3000, "9.80"), purchase("S005", 2500, "10.40"),
                     purchase("S001", 5000, "8.50")],
}  # fmt: skip

STRICTER: dict[str, list[ProcurementAction]] = {
    # capacity of one supplier summed over several orders (the challenge checks each order)
    "two_orders_over_cordillera_capacity": [CORDILLERA_3000, CORDILLERA_3000],
    # requested delivery on day 19: the challenge checks the lead time only
    "cordillera_delivered_on_day_19": [purchase("S004", 3000, "9.80", delivery=date(2026, 11, 7))],
    # expedites: the challenge does not check them (PRO-08, PRO-02)
    "expedite_not_allowed": [ExpeditePO(po_id="PO-2026-9001", days_gain=7, fee_pct=Decimal("6"))],
    "expedite_fee_not_the_contract": [
        ExpeditePO(po_id="PO-2026-9002", days_gain=7, fee_pct=Decimal("10"))
    ],
}


@pytest.mark.parametrize("actions", AGREE.values(), ids=AGREE.keys())
def test_both_gates_agree(actions: list[ProcurementAction]) -> None:
    first, last = challenge(actions), last_gate(actions)
    assert checks(last, "block") == checks(first, "block")
    assert checks(first, "warn") - OPTION_ONLY <= checks(last, "warn")


@pytest.mark.parametrize("actions", STRICTER.values(), ids=STRICTER.keys())
def test_the_last_gate_is_stricter_only_where_the_challenge_has_no_rule(
    actions: list[ProcurementAction],
) -> None:
    first, last = challenge(actions), last_gate(actions)
    assert checks(first, "block") < checks(last, "block")


def test_the_reference_plans_pass_both_gates() -> None:
    for plan in (PLAN_1, PLAN_2):
        assert not checks(challenge(plan), "block") and not checks(last_gate(plan), "block")


def test_a_purchase_built_like_the_options_passes_both() -> None:
    """The option builder asks for delivery at the lead time: the earliest day, like purchase()."""
    order = purchase("S004", 3000, "9.80")
    assert isinstance(order, CreatePO) and order == CORDILLERA_3000
    assert not checks(challenge([order]), "block") and not checks(last_gate([order]), "block")
