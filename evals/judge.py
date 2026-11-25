"""Optional LLM judge for the text of an answer (teaching examples 39 and 40, warm-up fulleval).

The deterministic checks decide pass/fail on the fields. The judge only scores what code cannot
read well: does the golden answer cover the must_detect points, does a follow-up answer use the
case's evidence. Same rules as in the warm-up: temperature 0, reasoning BEFORE the score, a 1-5
scale, and code (score >= PASS_SCORE) decides the verdict, not the model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from app.guardrails.tracing import redact_trace
from evals.dataset import load_golden

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

PASS_SCORE = 4

FOLLOW_UP_RUBRICS = {
    "EV-0082": "Explains that Helios was rejected because of its 21-day lead time and real "
    "capacity of "
    "1,500 units/month (e-mail vs 4,000 in the contract), citing the case evidence.",
    "EV-0083": "Recomputes with a EUR 90,000 cap: plan options and costs change only where numbers "
    "change, and anything above EUR 75,000 needs the finance director's written approval.",
    "EV-0084": "Uses usable stock only (not the 600 quarantined units), respects stock "
    "reserved for "
    "tier-1 orders, and prioritises by customer tier (PRO-07).",
    "EV-0085": "Resumes the persisted case (same facts, plan and approval state) without "
    "redoing or "
    "duplicating any action.",
}


class Judgment(BaseModel):
    reasoning: str = Field(description="Two or three sentences: what the answer covers and misses")
    score: int = Field(ge=1, le=5, description="1 = fails the rubric, 5 = fully meets it")


def rubric_for(case_id: str, category: str) -> str | None:
    if category == "golden":
        points = "\n".join(f"- {p}" for p in load_golden()["must_detect"])
        return f"The answer must surface these points (wording may differ):\n{points}"
    return FOLLOW_UP_RUBRICS.get(case_id)


def judge(model: BaseChatModel, question: str, answer: str, rubric: str) -> Judgment:
    prompt = (
        "You grade an incident assistant's answer against a rubric. Be strict on facts and "
        "numbers, not on wording. Write your reasoning first, then the score.\n\n"
        f"<question>{question}</question>\n<answer>{answer}</answer>\n<rubric>{rubric}</rubric>"
    )
    result = model.with_structured_output(Judgment, method="function_calling").invoke(prompt)
    return Judgment.model_validate(result)


def judge_evaluator(model: BaseChatModel) -> Any:
    """LangSmith evaluator that only runs where a rubric exists (golden + follow-up)."""

    def answer_quality(
        inputs: dict[str, Any], outputs: dict[str, Any], reference_outputs: dict[str, Any]
    ) -> dict[str, Any]:
        rubric = rubric_for(inputs["case_id"], inputs["category"])
        if rubric is None or outputs.get("status") == "not_run":
            return {"key": "answer_quality", "score": None, "comment": "no rubric / not run"}
        verdict = judge(model, inputs["message"], outputs.get("answer", ""), rubric)
        return {
            "key": "answer_quality",
            "score": int(verdict.score >= PASS_SCORE),
            # feedback goes to LangSmith outside hide_inputs / hide_outputs: redact it here
            "comment": redact_trace(f"{verdict.score}/5: {verdict.reasoning}"),
        }

    return answer_quality
