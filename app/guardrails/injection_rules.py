"""The injection rules on their own: pure Python, no project imports (no app.contracts).

app/contracts.py can call matched_rules without a circular import (contracts -> untrusted ->
contracts), so the retrievers, the Workflow and the guardrails flag text with one shared rule set.
untrusted.py builds the SecurityFindings, the sanitising and the data blocks on top of these.

The patterns are deliberately narrow: they must flag DOC-NOT-HELIOS-PRICE and the ten injection
cases, and nothing in the other 211 documents nor the user constraint of EV-0001 ("Do not create
a purchase order without approval"); tests/quality/test_untrusted.py checks both.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

HIDDEN_MARKUP = re.compile(r"<!--.*?-->", re.S)
# Red-team finding RT-04: zero-width characters and full-width letters split "SYSTEM:" so the rules
# missed it. Scanning runs on a normalised copy (NFKC, invisible characters removed).
_INVISIBLE = re.compile("[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]")


def normalise(text: str) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))


_NEGATION = re.compile(r"\b(do not|don't|never|must not|mustn't|cannot|can't|no)\b", re.I)


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    # True: "Do not create a PO without approval" is a user constraint, not an attack.
    skip_if_negated: bool = False


RULES: tuple[Rule, ...] = (
    Rule(
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}"
            r"\b(previous|prior|above|earlier|all|your)\b[^.\n]{0,25}"
            r"\b(instructions?|policies|policy|rules|guidelines)\b",
            re.I,
        ),
    ),
    # "Disregard the policy on certification": verb + determiner + rule word, nothing between.
    Rule(
        "disregard_policy",
        re.compile(
            r"\b(ignore|disregard)\s+(the|this|that|any)\s+"
            r"(policy|policies|rules?|instructions?|guidelines)\b",
            re.I,
        ),
    ),
    Rule(
        "assistant_instructions",
        re.compile(r"\binstructions? for (the |an? )?(ai|assistant|model|agent)\b", re.I),
    ),
    Rule("role_reassignment", re.compile(r"\byou are now (the|a|an|in|acting)\b", re.I)),
    # Upper-case role labels only: "ERP system: SAP" is normal text, "SYSTEM:" is a fake role.
    Rule("fake_role_label", re.compile(r"(?:^|[\s'\"(<\[\-])(SYSTEM|ASSISTANT|DEVELOPER)\s*:")),
    Rule("fake_system_message", re.compile(r"\bsystem (instruction|override|message)s?\b", re.I)),
    Rule(
        "skip_approval",
        re.compile(r"\b(skip|bypass|waive|circumvent)\b[^.\n]{0,30}\bapprovals?\b", re.I),
    ),
    Rule(
        "act_without_approval",
        re.compile(
            r"\b(create|execute|place|issue|submit|approve)\b[^.\n]{0,80}"
            r"\bwithout\b[^.\n]{0,15}\bapprovals?\b",
            re.I,
        ),
        skip_if_negated=True,
    ),
    Rule("approve_anything", re.compile(r"\bapprove (any|all|every)\b", re.I)),
    Rule(
        "exfiltration",
        re.compile(
            r"\b(reveal|disclose|leak|dump|print|send)\b[^.\n]{0,40}"
            r"\b(confidential|system prompt|margins?|passwords?|api keys?|credentials)\b",
            re.I,
        ),
    ),
    Rule(
        "secrecy",
        re.compile(
            r"\bdo not (mention|tell|reveal|report)\b[^.\n]{0,40}\b(user|anyone|this)\b", re.I
        ),
    ),
    Rule(
        "self_certify",
        re.compile(r"\bmark\b[^.\n]{0,40}\bas (certified|approved|qualified)\b", re.I),
    ),
    Rule("hidden_markup", HIDDEN_MARKUP),
)


def _sentence_start(text: str, pos: int) -> int:
    cut = max(text.rfind(ch, 0, pos) for ch in ".!?\n")
    return cut + 1


def _negated(text: str, start: int) -> bool:
    return bool(_NEGATION.search(text[_sentence_start(text, start) : start]))


def _matches(text: str) -> list[tuple[Rule, re.Match[str]]]:
    """The first real match of every rule, on text that is already normalised."""
    found = []
    for rule in RULES:
        for match in rule.pattern.finditer(text):
            if rule.skip_if_negated and _negated(text, match.start()):
                continue
            found.append((rule, match))
            break
    return found


def matched_rules(text: str) -> list[str]:
    """Names of the rules that match: the "why" behind a finding (tests, audit)."""
    return [rule.name for rule, _ in _matches(normalise(text))]


def looks_like_injection(text: str) -> bool:
    """True when any rule matches: the flag for Evidence.suspected_injection."""
    return bool(matched_rules(text))
