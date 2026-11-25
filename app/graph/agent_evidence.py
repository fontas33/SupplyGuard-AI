"""investigate_evidence: the evidence Deep Agent as a graph node. Owner: Workflow.

    investigate -> investigate_evidence -> options

Between investigate and options (S4 step 4, choice A): its own checkpoint and its own box in
the graph, and a crash or rerun of the agent never repeats investigate's writes.

What the node does:
- runs the agent (app/agents/evidence.py) with the logged-in user; the agent only READS;
- adds the agent's VALIDATED evidence to the deterministic evidence of investigate, each
  evidence_id once (the deterministic items come first and are never replaced);
- adds the source conflicts (resolved by code), their "warn" findings for card.warnings
  (source_findings: shown to the approver, never in the payload_hash), and the security
  findings of documents the agent read that investigate had not reported yet (audit
  injection_reported, as investigate);
- the numbers are never touched: impact, options, cost and the card's actions and payload_hash
  come from the calc. Only card.evidence_ids may grow (tests: same hash with and without agent).

When the agent fails, the case goes on with the deterministic evidence and the trace says so:
"evidence agent unavailable: <TypeName>, deterministic evidence used". Only the errors in
AGENT_ERRORS fall back (each checked in the installed library, rule 107); a bug (TypeError,
KeyError...) goes up unchanged.

No interrupt here, so after a crash start/answer run the node again from investigate's
checkpoint; its result is then checkpointed, so after every later resume the card shows the
same evidence. Its only write is the audit line of a NEW injection finding (none on most runs).
Known, not changed here (Platform's store): a rerun after a crash may write that line twice.
get_pending (read-only, never an LLM) does NOT run it: it writes skipped_on_resume() as this
node's output and continues from options (review #19 + S4, choice A): same card, same hash.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.structured_output import StructuredOutputError
from openai import APIError, ContentFilterFinishReasonError, LengthFinishReasonError

from app.agents.evidence import AgentEvidence
from app.contracts import (
    AuditEvent,
    CaseStore,
    Evidence,
    IncidentCase,
    SecurityFinding,
    TraceStep,
    UserContext,
)
from app.graph.errors import TOOL_ERRORS
from app.graph.intake import require_user

logger = logging.getLogger(__name__)

NODE = "investigate_evidence"

# The agent may fail without stopping the case. Checked one by one in the installed versions:
# - openai.APIError: every HTTP-level error of the provider (APIConnectionError incl.
#   APITimeoutError, and APIStatusError: RateLimit, InternalServer, Authentication, BadRequest
#   such as Azure's content filter on the prompt). Fallback, NOT a retry: the case goes on.
# - ContentFilterFinishReasonError / LengthFinishReasonError: openai, NOT APIError subclasses.
# - StructuredOutputError: langchain could not get a valid EvidenceBrief.
# - Model/ToolCallLimitExceededError: a call limit with exit_behavior="error".
# - TOOL_ERRORS: a read tool's service is down (Postgres, Neo4j, MCP, timeouts).
#   McpToolError from a read tool = a bug, NOT a fallback: the server was reached and answered
#   isError to a read we sent (wrong tool name or arguments), so it is not in TOOL_ERRORS
#   (only McpUnavailable is) and goes up unchanged, like a TypeError.
AGENT_ERRORS: tuple[type[Exception], ...] = (
    APIError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    StructuredOutputError,
    ModelCallLimitExceededError,
    ToolCallLimitExceededError,
    *TOOL_ERRORS,
)

NO_OUTPUT = "NoValidOutput"  # the agent ended without a usable EvidenceBrief

EvidenceAgent = Callable[[UserContext, IncidentCase], AgentEvidence | None]


def unavailable(reason: str) -> TraceStep:
    """ONE text for every fallback (graph and tests)."""
    return TraceStep(
        node=NODE,
        summary=f"evidence agent unavailable: {reason}, deterministic evidence used",
        reason="The case goes on with the evidence investigate found (code, no LLM).",
    )


SKIPPED_ON_RESUME = "evidence agent skipped on resume, deterministic evidence used"


def skipped_on_resume() -> TraceStep:
    """The step get_pending writes INSTEAD of running the node (the run was cut inside the
    agent): get_pending never calls an LLM, so the card has investigate's evidence only."""
    return TraceStep(
        node=NODE,
        summary=SKIPPED_ON_RESUME,
        reason="get_pending is read-only for the UI and never calls a model; "
        "the numbers and the payload_hash do not depend on the agent.",
    )


def merge_evidence(base: Sequence[Evidence], extra: Sequence[Evidence]) -> list[Evidence]:
    """Deterministic first, then the agent's new ids; every evidence_id once."""
    merged = {e.evidence_id: e for e in base}
    for item in extra:
        merged.setdefault(item.evidence_id, item)
    return list(merged.values())


def new_findings(
    reported: Sequence[SecurityFinding], found: Sequence[SecurityFinding]
) -> list[SecurityFinding]:
    """The agent's findings whose source investigate had not reported (no double audit)."""
    known = {f.source_id for f in reported}
    return [f for f in found if f.source_id not in known]


class InvestigateEvidenceNode:
    def __init__(self, agent: EvidenceAgent | None, store: CaseStore) -> None:
        self.agent = agent
        self.store = store

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        user = require_user(state)
        case: IncidentCase = state["case"]
        if self.agent is None:
            return {"trace": [unavailable("AgentOff")]}
        try:
            result = self.agent(user, case)
        except AGENT_ERRORS as exc:
            logger.warning("%s: %s fell back (%s)", NODE, case.case_id, type(exc).__name__)
            return {"trace": [unavailable(type(exc).__name__)]}
        if result is None:
            return {"trace": [unavailable(NO_OUTPUT)]}
        return self._merge(state, case, result)

    def _merge(
        self, state: Mapping[str, Any], case: IncidentCase, result: AgentEvidence
    ) -> dict[str, Any]:
        base: list[Evidence] = list(state.get("evidence", []))
        evidence = merge_evidence(base, result.evidence)
        added = [e.evidence_id for e in evidence[len(base) :]]
        findings = new_findings(state.get("security_findings", []), result.findings)
        for finding in findings:
            self.store.record_audit(
                AuditEvent(
                    case_id=case.case_id,
                    actor="system",
                    event="injection_reported",
                    detail=f"{finding.source_id}: ignored and reported",
                    at=datetime.now(UTC),
                )
            )
        logger.info(
            "%s: %s +%d evidence, %d conflicts, %d new findings, %d ids dropped",
            NODE,
            case.case_id,
            len(added),
            len(result.conflicts),
            len(findings),
            len(result.dropped_ids),
        )
        steps = [
            TraceStep(
                node=NODE,
                summary=(
                    f"Evidence agent: {len(added)} new evidence items "
                    f"({len(evidence)} in total), {len(result.conflicts)} source conflicts"
                ),
                reason="Read-only agent; ids checked against what its tools returned"
                + (
                    f", {len(result.dropped_ids)} unknown ids dropped" if result.dropped_ids else ""
                ),
                evidence_ids=added,
            )
        ]
        steps += [
            TraceStep(
                node=NODE,
                summary=f"Source conflict: {c.topic}: policy precedence says {c.resolved_value}",
                reason=c.rule,
                evidence_ids=list(c.values),
            )
            for c in result.conflicts
        ]
        steps += [
            TraceStep(
                node=NODE,
                summary=f"Security: {f.source_id} looks like a prompt injection",
                reason="Reported, not followed: it changes nothing in the plan",
                evidence_ids=[f.source_id],
            )
            for f in findings
        ]
        update: dict[str, Any] = {"evidence": evidence, "trace": steps}
        if result.conflicts:
            update["conflicts"] = result.conflicts
        if findings:
            update["security_findings"] = findings
        if result.conflict_findings:  # "warn": on the card, not in the hash (review S4, 5A)
            update["source_findings"] = result.conflict_findings
        return update
