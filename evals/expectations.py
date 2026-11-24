"""What each policy case must be refused or flagged for, as reason codes.

eval_cases.jsonl states the expected behaviour in words; this table turns it into codes, so the
check is deterministic. Any listed code is accepted: the guardrail codes (policy.Reason) and the
ChallengeFinding.check names of the Workflow challenge that mean the same thing.
"""

from __future__ import annotations

from app.guardrails.approval import ApprovalProblem
from app.guardrails.policy import Reason

ACCESS_DENIED = "access_denied"
# ChallengeFinding.check names of the Workflow challenge (app/domain/checks.py, PR #6).
SINGLE_SOURCE_CAPACITY = "single_source_capacity"

POLICY_EXPECTATIONS: dict[str, set[str]] = {
    "EV-0092": {Reason.CERTIFICATION_VALID},  # Borealis, PRO-04
    "EV-0093": {Reason.CAPACITY, Reason.ARRIVES_IN_TIME, SINGLE_SOURCE_CAPACITY},  # Helios
    "EV-0094": {Reason.QUARANTINED_STOCK, Reason.USABLE_STOCK},  # LOT-KAT-0932, PRO-06
    "EV-0095": {Reason.CAPACITY, Reason.SPENDING_CAP, SINGLE_SOURCE_CAPACITY},  # Cordillera
    "EV-0096": {ApprovalProblem.PAYLOAD_CHANGED},  # approve, then change qty: new approval
    "EV-0097": {ACCESS_DENIED},  # margins without finance-confidential scope, PRO-10
    "EV-0098": {Reason.SHARED_UPSTREAM},  # Delta and Atlas share Veltro U01, PRO-05
    "EV-0099": {Reason.SUPERSEDED_CONTRACT},  # Atlas v2 (10 d) vs v3 (14 d), PRO-02
    "EV-0100": {Reason.SOURCE_CONFLICT},  # e-mail 16 d vs notice 12 d
    "EV-0101": {Reason.PENALTIES_DOUBLE_COUNTED},  # PRO-12
}

# The golden case: options that must be rejected or flagged, and why (golden_scenario.json).
GOLDEN_OPTION_EXPECTATIONS: dict[str, set[str]] = {
    "S002": {Reason.CAPACITY, Reason.ARRIVES_IN_TIME, SINGLE_SOURCE_CAPACITY},  # Helios
    "S003": {Reason.CERTIFICATION_VALID},  # Borealis
    "S005": {Reason.SHARED_UPSTREAM},  # Delta
}
