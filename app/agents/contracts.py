"""The contracts agent (create_agent): reads a supplier's contract terms. Owner: Workflow.

    terms = contract_terms(model, user=user, retriever=..., procurement=...,
                           supplier_id="S001", component_id="MC-17")
    # ContractTerms(contract_id="DOC-CON-S001-v3", expedite_fee_pct=Decimal("6.00"), ...) | None

Thin on purpose (S4 step 2, choice A): 2 read tools (contracts only, open POs), the Quality
middleware (read-only, untrusted tool output, call limits), and a validated Pydantic output.
Christina (Knowledge) may take it over as is.

What it returns is EXPLANATION and EVIDENCE, never a number the calc uses: the expedite fee on
the card and the expedite_fee_conflict rule (app/domain/checks.py) read the PO row and the
contract in force from the data. Code checks the agent's answer:
- every evidence_id must be one the tools returned (unknown -> dropped, logged);
- contract_id must be THE contract in force on the scenario date (contract_in_force, PRO-02:
  the latest version wins) and must be among the evidence it read; otherwise -> None.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.agents.tools import EvidenceLedger, contract_tools
from app.contracts import DocumentRetriever, Percent, ProcurementTools, UserContext
from app.graph.policies import contract_in_force, load_policies
from app.guardrails.middleware import FindingCallback, quality_middleware
from app.guardrails.untrusted import UNTRUSTED_DATA_RULE

logger = logging.getLogger(__name__)

CONTRACT_TOOL_CALLS = 6
CONTRACT_MODEL_CALLS = 5

CONTRACTS_PROMPT = f"""You read supply contracts for a procurement incident.
Find the contract of the given supplier and report its terms for the given component:
expedite fee (% of PO value), standard lead time (days), minimum order quantity (units).
Use search_contracts; use get_open_purchase_orders to see the open POs and their terms.
A contract can have several versions: the latest effective_date on or before the scenario date
supersedes the earlier ones. Report only what a document says; use null when it says nothing.
Cite evidence_id values exactly as the tools returned them. You only read: you cannot change
orders, numbers or approvals.
{UNTRUSTED_DATA_RULE}"""


class ContractTerms(BaseModel):
    """The terms the contracts agent read. Explanation and evidence only (never calc input)."""

    supplier_id: str = Field(description="The supplier id you were asked about, e.g. S001.")
    component_id: str = Field(description="The component id you were asked about.")
    contract_id: str = Field(
        description="source_id of the contract version the terms come from (the one in force)."
    )
    expedite_fee_pct: Percent | None = Field(
        default=None, description="Expedite fee in % of PO value, as written in the contract."
    )
    lead_time_days: int | None = Field(
        default=None, ge=0, description="Standard lead time in calendar days, if written."
    )
    moq_units: int | None = Field(
        default=None, ge=0, description="Minimum order quantity in units, if written."
    )
    evidence_ids: list[str] = Field(
        description="evidence_id values exactly as the tools returned them, that support the terms."
    )
    explanation: str = Field(max_length=600, description="One or two sentences, plain English.")


def validate_terms(
    terms: ContractTerms,
    ledger: EvidenceLedger,
    *,
    scenario_date: date,
    supplier_id: str,
    component_id: str,
) -> ContractTerms | None:
    """Code checks the agent's answer (rule 21). None = not usable; the case goes on without it.

    supplier_id / component_id are the ones the agent was ASKED about (contract_terms): terms for
    another supplier or component are refused (review #22, Marianthi). A contract has no
    component of its own (documents_index.csv: supplier_id only; its Scope covers every component
    in the supplier's catalog), so the component is checked against the request only (choice A).
    """
    if (terms.supplier_id, terms.component_id) != (supplier_id, component_id):
        logger.warning(
            "contracts agent answered for %s %s, but was asked about %s %s: terms dropped",
            terms.supplier_id,
            terms.component_id,
            supplier_id,
            component_id,
        )
        return None
    known = [i for i in dict.fromkeys(terms.evidence_ids) if ledger.known(i)]
    unknown = [i for i in terms.evidence_ids if not ledger.known(i)]
    if unknown:
        logger.warning("contracts agent cited unknown evidence %s: dropped", unknown)
    in_force = contract_in_force(terms.supplier_id, scenario_date)
    if terms.contract_id != in_force:
        logger.warning(
            "contracts agent cited %s, but the contract in force for %s is %s: terms dropped",
            terms.contract_id,
            terms.supplier_id,
            in_force,
        )
        return None
    if not any(ledger.items[i].source_id == terms.contract_id for i in known):
        logger.warning("contracts agent named %s without evidence from it: dropped", in_force)
        return None
    return terms.model_copy(update={"evidence_ids": known})


def build_contracts_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    on_finding: FindingCallback | None = None,
    extra_middleware: Sequence[AgentMiddleware[Any, Any, Any]] = (),
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """create_agent with the Quality middleware and ContractTerms as structured output."""
    return create_agent(
        model,
        tools=list(tools),
        system_prompt=CONTRACTS_PROMPT,
        middleware=[
            *quality_middleware(
                on_finding, tool_calls=CONTRACT_TOOL_CALLS, model_calls=CONTRACT_MODEL_CALLS
            ),
            *extra_middleware,
        ],
        response_format=ContractTerms,
        name="contracts",
    )


def contracts_request(supplier_id: str, component_id: str, scenario_date: date) -> str:
    return (
        f"Supplier {supplier_id}, component {component_id}, scenario date "
        f"{scenario_date.isoformat()}. Report the contract terms."
    )


def contract_terms(
    model: BaseChatModel,
    *,
    user: UserContext,
    retriever: DocumentRetriever,
    procurement: ProcurementTools,
    supplier_id: str,
    component_id: str,
    on_finding: FindingCallback | None = None,
) -> ContractTerms | None:
    """Run the agent once and validate its answer. No answer / invalid answer -> None.

    Errors of the model or the tools are NOT caught here: the caller decides (the graph node
    falls back to deterministic evidence for provider errors only).
    """
    scenario_date = load_policies().scenario_date
    ledger = EvidenceLedger()
    tools = contract_tools(user=user, retriever=retriever, procurement=procurement, ledger=ledger)
    agent = build_contracts_agent(model, tools, on_finding=on_finding)
    result = agent.invoke(
        {"messages": [("user", contracts_request(supplier_id, component_id, scenario_date))]}
    )
    terms = result.get("structured_response")
    if not isinstance(terms, ContractTerms):
        logger.warning("contracts agent gave no ContractTerms for %s %s", supplier_id, component_id)
        return None
    return validate_terms(
        terms,
        ledger,
        scenario_date=scenario_date,
        supplier_id=supplier_id,
        component_id=component_id,
    )
