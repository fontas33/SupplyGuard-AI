"""The demo's fallback for the follow-ups (EV-0082..0085) while the UI does not call follow_up().

    uv run python -m app.graph.follow_up_cli --user u-pm-01 --case <case_id> \
        "Why did you reject Supplier Helios?"
    uv run python -m app.graph.follow_up_cli --user u-pm-01 \
        "Resume the case I was reviewing yesterday."

Owner: Workflow. No logic of its own: the phrase goes through parse_follow_up (the UI's parser) and
the answer through the SAME WorkflowBridge.follow_up as the UI (access check, finance scope,
read-only, no LLM). The user comes from --user (users.csv), as the UI takes it from the login: a
user who may not see the case gets "not available", as in the UI.

Exit codes: 0 answered · 1 the bridge refused (not available, no card, ...) · 2 bad input (an
unknown phrase: the four exact phrases are printed; an unknown user; --case missing).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence

from app.contracts import BridgeError, FollowUpKind, WorkflowBridgeProtocol
from app.fakes import load_users
from app.graph.follow_up import parse_follow_up

# The four phrases of the demo, word for word as in the eval dataset (EV-0082..0085; a test
# checks both: each is in the dataset and parse_follow_up recognises it).
PHRASES = (
    "Why did you reject Supplier Helios?",
    "What changes if we increase the spending limit to EUR 90,000?",
    "Can we protect our highest-priority customers using existing stock?",
    "Resume the case I was reviewing yesterday.",
)
OK, REFUSED, BAD_INPUT = 0, 1, 2


def real_bridge() -> WorkflowBridgeProtocol:
    """The app's bridge on the Postgres checkpoints. Builds a model client but never calls it."""
    from app.graph.bridge import WorkflowBridge

    return WorkflowBridge.real()


def main(
    argv: Sequence[str] | None = None,
    *,
    bridge: Callable[[], WorkflowBridgeProtocol] = real_bridge,
) -> int:
    parser = argparse.ArgumentParser(description="Ask one follow-up on a case (read-only).")
    parser.add_argument("phrase", help="one of the four exact follow-up phrases")
    parser.add_argument("--user", required=True, help="user_id from users.csv, e.g. u-pm-01")
    parser.add_argument("--case", help="the case_id (not needed for 'Resume the case ...')")
    args = parser.parse_args(argv)

    query = parse_follow_up(args.phrase)
    if query is None:
        print(f"Not a follow-up: {args.phrase!r}. Use one of:", file=sys.stderr)
        for phrase in PHRASES:
            print(f"  {phrase}", file=sys.stderr)
        return BAD_INPUT
    users = load_users()
    if args.user not in users:
        print(f"Unknown user {args.user!r}. Use one of: {', '.join(users)}", file=sys.stderr)
        return BAD_INPUT
    resume = query.kind is FollowUpKind.RESUME_LATEST
    if not resume and not args.case:
        print("This follow-up is about one case: pass --case <case_id>.", file=sys.stderr)
        return BAD_INPUT

    try:
        answer = bridge().follow_up(
            users[args.user],
            None if resume else args.case,
            query.kind,
            supplier=query.supplier,
            new_cap_eur=query.new_cap_eur,
        )
    except BridgeError as exc:
        print(str(exc), file=sys.stderr)
        return REFUSED
    print(f"[{answer.status}] {answer.text}")
    if answer.evidence_ids:
        print(f"sources: {', '.join(answer.evidence_ids)}")
    return OK


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    sys.exit(main())
