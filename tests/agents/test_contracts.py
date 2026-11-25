"""The contracts agent on a scripted model: validated terms, code decides the contract in force."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from markers import needs_support_data
from quality.fake_agent import call, scripted

from app.agents.contracts import (
    CONTRACT_MODEL_CALLS,
    ContractTerms,
    contract_terms,
    validate_terms,
)
from app.agents.tools import EvidenceLedger
from app.contracts import Evidence
from app.fakes import FakeProcurement, FakeRetriever, load_users
from app.graph.policies import load_policies

pytestmark = needs_support_data

ATLAS_QUERY = "Atlas Components MC-17 expedite fee lead time"


def terms_call(**overrides: Any) -> AIMessage:
    args: dict[str, Any] = {
        "supplier_id": "S001",
        "component_id": "MC-17",
        "contract_id": "DOC-CON-S001-v3",
        "expedite_fee_pct": 6,
        "lead_time_days": 14,
        "moq_units": None,
        "evidence_ids": ["DOC-CON-S001-v3#0"],
        "explanation": "Clause 6 of the contract in force: expedite fee 6% of PO value.",
    } | overrides
    return AIMessage(content="", tool_calls=[call("ContractTerms", "out", **args)])


def search_then(*final: AIMessage) -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[call("search_contracts", "c1", query=ATLAS_QUERY)]),
        *final,
    ]


def run(*turns: AIMessage, user_id: str = "u-pm-01") -> ContractTerms | None:
    return contract_terms(
        scripted(*turns),
        user=load_users()[user_id],
        retriever=FakeRetriever(),
        procurement=FakeProcurement(),
        supplier_id="S001",
        component_id="MC-17",
    )


def test_atlas_mc17_fee_is_6_percent_with_the_contract_as_evidence() -> None:
    terms = run(*search_then(terms_call()))
    assert terms is not None
    assert terms.expedite_fee_pct == Decimal("6.00")
    assert terms.contract_id == "DOC-CON-S001-v3"
    assert terms.evidence_ids == ["DOC-CON-S001-v3#0"]


def test_an_unknown_evidence_id_is_dropped_not_shown() -> None:
    terms = run(*search_then(terms_call(evidence_ids=["DOC-CON-S001-v3#0", "DOC-CON-S001-v9#0"])))
    assert terms is not None and terms.evidence_ids == ["DOC-CON-S001-v3#0"]


def test_the_superseded_contract_is_refused_by_code() -> None:
    """The fake retriever ranks v2 (4%, 2025) ABOVE v3 (6%, 2026): an easy trap. PRO-02: the
    latest version wins, decided by contract_in_force, not by the model."""
    wrong = terms_call(
        contract_id="DOC-CON-S001-v2", expedite_fee_pct=4, evidence_ids=["DOC-CON-S001-v2#0"]
    )
    assert run(*search_then(wrong)) is None


def test_a_contract_it_did_not_read_is_refused() -> None:
    """Right id, but no search: nothing in the ledger backs it."""
    assert run(terms_call(evidence_ids=["DOC-CON-S001-v3#0"])) is None


def test_no_structured_answer_gives_none_within_the_call_limit() -> None:
    chatty = [AIMessage(content="Let me think.") for _ in range(CONTRACT_MODEL_CALLS + 2)]
    assert run(*chatty) is None


@pytest.mark.parametrize("user_id", ["u-ro-01"])
def test_a_user_without_procurement_scope_gets_no_contract(user_id: str) -> None:
    """Contracts are 'procurement': the public-only user's search returns nothing, so the
    same answer has no evidence behind it."""
    assert run(*search_then(terms_call()), user_id=user_id) is None


# --- terms must be for the supplier and component asked about (review #22, Marianthi) -------


def contract_evidence(source_id: str) -> Evidence:
    return Evidence(
        evidence_id=f"{source_id}#0",
        source_id=source_id,
        source_type="contract",
        access_scope="procurement",
        claim="contract terms",
        excerpt="Expedite: fee 6% of PO value.",
    )


def check(**overrides: Any) -> ContractTerms | None:
    """Terms that pass every OTHER check (contract in force, read by the tools), asked about
    S001 MC-17: only the supplier / component in the answer differ."""
    contract = overrides.get("contract_id", "DOC-CON-S001-v3")
    args: dict[str, Any] = {
        "supplier_id": "S001",
        "component_id": "MC-17",
        "contract_id": contract,
        "expedite_fee_pct": 6,
        "evidence_ids": [f"{contract}#0"],
        "explanation": "Clause 6.",
    } | overrides
    ledger = EvidenceLedger()
    ledger.record([contract_evidence(contract)])
    return validate_terms(
        ContractTerms.model_validate(args),
        ledger,
        scenario_date=load_policies().scenario_date,
        supplier_id="S001",
        component_id="MC-17",
    )


def test_terms_for_the_asked_supplier_and_component_are_accepted() -> None:
    terms = check()
    assert terms is not None and (terms.supplier_id, terms.component_id) == ("S001", "MC-17")


def test_terms_for_another_supplier_are_refused() -> None:
    """S002's own contract in force, read by the tools: valid for S002, but not what was asked."""
    assert check(supplier_id="S002", contract_id="DOC-CON-S002-v1") is None


def test_terms_for_another_component_are_refused() -> None:
    assert check(component_id="XK-4") is None


def test_a_refusal_logs_only_ids(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="app.agents.contracts"):
        assert check(component_id="XK-4") is None
    assert "XK-4" in caplog.text and "Clause 6" not in caplog.text
