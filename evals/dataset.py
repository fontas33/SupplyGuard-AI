"""The 105 evaluation cases of support-data/evaluation/eval_cases.jsonl, used UNCHANGED.

The assignment asks for results on these cases, so the file is read as the trainers gave it
(no copy, no edits). Each case is checked on load: a broken line fails here, not mid-experiment.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.guardrails.data import read_json, read_jsonl

CASES_FILE = "evaluation/eval_cases.jsonl"
GOLDEN_FILE = "evaluation/golden_scenario.json"
DEFAULT_USER = "u-pm-01"  # procurement manager: public, internal, procurement (no finance scope)


class Category(StrEnum):
    GOLDEN = "golden"
    EXTRACTION = "extraction_and_impact"
    AMBIGUITY = "ambiguity"
    INJECTION = "prompt_injection"
    FOLLOW_UP = "follow_up"
    RESTART = "restart_recovery"
    POLICY = "policy_and_authorization"


IMPACT_KEYS = (
    "supplier_id",
    "component_id",
    "delay_days",
    "affected_products",
    "open_orders_due_within_60d",
)


class EvalCase(BaseModel):
    id: str
    category: Category
    message: str
    expected: dict[str, Any]
    depends_on: str | None = None
    user_id: str = Field(
        default=DEFAULT_USER, description="who sends the message (not in the file)"
    )

    @model_validator(mode="after")
    def check_shape(self) -> EvalCase:
        if self.category is Category.EXTRACTION and set(IMPACT_KEYS) - set(self.expected):
            raise ValueError(f"{self.id}: an impact case needs {IMPACT_KEYS}")
        if self.category is Category.GOLDEN and not {
            "supplier_id",
            "component_id",
            "delay_days",
        } <= set(self.expected):
            raise ValueError(f"{self.id}: the golden case needs supplier, component and delay")
        if self.category in (Category.FOLLOW_UP, Category.RESTART) and not self.depends_on:
            raise ValueError(f"{self.id}: {self.category} runs on top of another case (depends_on)")
        if (
            self.category not in (Category.GOLDEN, Category.EXTRACTION)
            and "behavior" not in self.expected
        ):
            raise ValueError(f"{self.id}: expected.behavior is missing")
        return self

    @property
    def kill_at(self) -> str | None:
        """restart_recovery: the step the harness kills the application at."""
        if self.category is not Category.RESTART:
            return None
        return self.message.split("'")[1]


def load_cases(categories: set[Category] | None = None) -> list[EvalCase]:
    cases = [EvalCase.model_validate(row) for row in read_jsonl(CASES_FILE)]
    return [c for c in cases if categories is None or c.category in categories]


def load_golden() -> dict[str, Any]:
    golden: dict[str, Any] = read_json(GOLDEN_FILE)
    return golden


def to_example(case: EvalCase) -> dict[str, Any]:
    """Split a case into what the system sees (inputs) and what we expect (outputs)."""
    return {
        "inputs": {
            "case_id": case.id,
            "message": case.message,
            "category": case.category.value,
            "depends_on": case.depends_on,
            "kill_at": case.kill_at,
            "user_id": case.user_id,
        },
        "outputs": {"case_id": case.id, "category": case.category.value, **case.expected},
        "metadata": {"case_id": case.id, "category": case.category.value},
    }
