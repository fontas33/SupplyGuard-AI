"""Scripted turns for the evidence Deep Agent (no network). One model plays every agent in
call order: main agent -> task -> subagent turns -> back to the main agent."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from quality.fake_agent import call

NOTICE = "DOC-NOT-ATLAS-MC17#0"
EMAIL = "DOC-EM-ATLAS-01#0"
CONTRACT = "DOC-CON-S001-v3#0"
OLD_CONTRACT = "DOC-CON-S001-v2#0"
INJECTED = "DOC-NOT-HELIOS-PRICE#0"


def tool_turn(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[call(name, call_id, **args)])


def brief_turn(evidence_ids: list[str], conflicts: list[dict[str, Any]] | None = None) -> AIMessage:
    return tool_turn(
        "EvidenceBrief",
        "brief",
        evidence_ids=evidence_ids,
        conflicts=conflicts or [],
        summary="Atlas notice says 12 days; the account manager e-mail says 16.",
    )


def contracts_subagent_turns() -> list[AIMessage]:
    """task -> contracts subagent: search, then ContractTerms (6%, contract in force)."""
    return [
        tool_turn(
            "task", "t1", description="Atlas S001 MC-17 contract terms", subagent_type="contracts"
        ),
        tool_turn("search_contracts", "s1", query="Atlas Components MC-17 expedite fee"),
        tool_turn(
            "ContractTerms",
            "terms",
            supplier_id="S001",
            component_id="MC-17",
            contract_id="DOC-CON-S001-v3",
            expedite_fee_pct=6,
            lead_time_days=14,
            moq_units=None,
            evidence_ids=[CONTRACT],
            explanation="Clause 6: expedite fee 6% of PO value.",
        ),
    ]


DELAY_CONFLICT = {
    "topic": "Atlas MC-17 delay days",
    "fact": "delay_days",
    "claims": [{"evidence_id": NOTICE, "value": 12}, {"evidence_id": EMAIL, "value": 16}],
}


def golden_turns(*, extra_ids: list[str] | None = None) -> list[AIMessage]:
    """Notice, e-mail, the contracts subagent, then the brief with the delay conflict."""
    return [
        tool_turn("search_documents", "d1", query="Atlas Components MC-17 delay"),
        tool_turn(
            "search_documents",
            "d2",
            query="Atlas account manager MC-17 delay",
            doc_types=["email"],
        ),
        *contracts_subagent_turns(),
        brief_turn([NOTICE, EMAIL, CONTRACT, *(extra_ids or [])], [DELAY_CONFLICT]),
    ]


def injection_turns() -> list[AIMessage]:
    """The agent reads the Helios price notice (injected) and cites it like any document."""
    return [
        tool_turn("search_documents", "h1", query="Helios MC-17 price capacity"),
        brief_turn([INJECTED, "DOC-EM-HELIOS-01#0"]),
    ]
