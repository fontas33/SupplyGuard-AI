"""Quality: guardrails for SupplyGuard AI (defence in depth, guide 07 sections 5 and 10).

Five layers, each usable on its own and tested on the provided support-data:

1. Input       untrusted.sanitize_message     embedded instructions in the user's message
2. Retrieval   access.scope_filter            documents outside the user's scopes never come back
               untrusted.wrap_untrusted       retrieved text and tool results are DATA (PRO-11)
3. Decision    policy.check_plan              certification, cap, quarantine, capacity, upstream
4. Action      approval.authorize_execution   approval bound to the exact payload (PRO-03)
               middleware.quality_middleware  read-only agents, call limits, tool-result scanning
5. Output      access.redact_for_scope        no finance-confidential text without the scope

tracing.trace_config / redacting_client: one LangSmith thread per case, no finance values in traces.
Everything here is deterministic code: a prompt can be talked out of a rule, code cannot.
The types are the shared ones of app/contracts.py (UserContext, SecurityFinding, the actions,
ChallengeFinding, ApprovalRequest / ApprovalDecision, payload_hash, make_idempotency_key).
See evals/README.md for who calls what, and evals/REDTEAM.md for the attacks it stops.
"""
