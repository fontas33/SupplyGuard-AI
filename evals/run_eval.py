"""Score a target on the 105 cases with the checks of evals/evaluators.py.

    uv run python -m evals.run_eval --local                    # baseline, table in the terminal
    uv run python -m evals.run_eval --local --category golden  # one category
    uv run python -m evals.run_eval                            # LangSmith experiment
    uv run python -m evals.run_eval --target app.graph.eval_adapter:run_case --judge

--target: "baseline" (evals/baseline.py, rules only) or "module:function" for the real system.
The function takes the example inputs (case_id, message, category, depends_on, kill_at, user_id)
and returns a CaseOutput or a dict of the same shape (evals/case_output.py).
--judge adds the LLM judge (evals/judge.py) with the project's model (app.config.get_chat_model,
temperature 0). It is the same model as the system: evals/REDTEAM.md lists that bias.
"""

from __future__ import annotations

import argparse
import importlib
import os
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from evals.dataset import Category, load_cases, to_example
from evals.evaluators import CHECKS, checks_for, supplyguard_evaluator
from evals.upload_dataset import DATASET_NAME

Target = Callable[[dict[str, Any]], dict[str, Any]]


def load_target(spec: str) -> Target:
    if spec == "baseline":
        from evals.baseline import target as baseline_target

        return baseline_target
    module_name, _, func_name = spec.partition(":")
    if not func_name:
        raise SystemExit(f"--target must be 'baseline' or 'module:function', got {spec!r}")
    func = getattr(importlib.import_module(module_name), func_name)

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        result = func(inputs)
        return result.model_dump(mode="json") if isinstance(result, BaseModel) else dict(result)

    return target


def evaluate_locally(
    target: Target, categories: set[Category] | None = None
) -> dict[str, dict[str, bool | None]]:
    """{case_id: {check: result}}; an exception in the target counts as a failed case."""
    results: dict[str, dict[str, bool | None]] = {}
    for case in load_cases(categories):
        example = to_example(case)
        try:
            outputs = target(example["inputs"])
        except Exception as exc:  # noqa: BLE001 - one broken case must not stop the run
            outputs = {
                "case_id": case.id,
                "status": "error",
                "answer": f"{type(exc).__name__}: {exc}",
            }
        results[case.id] = checks_for(outputs, example["outputs"], example["inputs"])
        if outputs.get("status") == "error":
            results[case.id] = {k: False for k in results[case.id]}
    return results


def summarize(
    results: dict[str, dict[str, bool | None]],
) -> dict[str, dict[str, tuple[int, int, int]]]:
    """{category: {check: (passed, failed, not_run)}}."""
    by_case = {c.id: c.category.value for c in load_cases()}
    table: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for case_id, checks in results.items():
        for name, passed in checks.items():
            table[by_case[case_id]][name][0 if passed is True else 1 if passed is False else 2] += 1
    return {
        cat: {name: (p, f, n) for name, (p, f, n) in checks.items()}
        for cat, checks in table.items()
    }


def print_table(results: dict[str, dict[str, bool | None]]) -> None:
    """Plain ASCII for the Windows terminal: one block per category, one line per check."""
    order = [check.name for check in CHECKS]
    for category, checks in summarize(results).items():
        print(f"\n{category}")
        for name in sorted(checks, key=order.index):
            p, f, n = checks[name]
            note = f"  ({n} not run)" if n else ""
            print(f"  {name:36} {p:>3}/{p + f:<3}{note}")
    failed = sorted(
        cid for cid, checks in results.items() if any(v is False for v in checks.values())
    )
    print(
        f"\ncases with a failed check: {len(failed)}"
        + (f" ({', '.join(failed[:15])}...)" if failed else "")
    )


def judge_model() -> Any:
    from app.config import get_chat_model

    return get_chat_model(temperature=0.0, max_retries=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--target", default="baseline")
    parser.add_argument("--local", action="store_true", help="print scores, send nothing")
    parser.add_argument("--category", choices=[c.value for c in Category], action="append")
    parser.add_argument(
        "--judge", action="store_true", help="add the LLM judge (LangSmith runs only)"
    )
    args = parser.parse_args()

    target = load_target(args.target)
    categories = {Category(c) for c in args.category} if args.category else None
    if args.local:
        print_table(evaluate_locally(target, categories))
        return

    from langsmith import evaluate

    from app.guardrails.tracing import install_redacting_client, redacting_client
    from evals.upload_dataset import load_langsmith_env

    load_langsmith_env()
    install_redacting_client()  # .env may turn tracing on only now: the judge's calls too
    evaluators: list[Any] = [supplyguard_evaluator]
    if args.judge:
        from evals.judge import judge_evaluator

        evaluators.append(judge_evaluator(judge_model()))
    label = "baseline" if args.target == "baseline" else args.target.split(":")[0]
    evaluate(
        target,
        data=DATASET_NAME,
        evaluators=evaluators,
        experiment_prefix=f"supplyguard-{label}",
        description=f"run_eval.py --target {args.target}",
        metadata={
            "target": args.target,
            # which model answered (none for the baseline), to compare experiments later
            "model": None
            if args.target == "baseline"
            else os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
            "judge": os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT") if args.judge else None,
        },
        max_concurrency=1,  # follow-up cases read the state the golden case left behind
        # the runs of the target (the graph) take the client of this parent run: redacting
        client=redacting_client(),
    )


if __name__ == "__main__":
    main()
