"""The eval harness itself: dataset unchanged, checks right, baseline end to end, retrieval."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from app.guardrails.access import get_user
from evals.baseline import find_supplier, impact
from evals.case_output import CaseOutput, RejectedOption
from evals.dataset import Category, load_cases, to_example
from evals.evaluators import checks_for, supplyguard_evaluator
from evals.retrieval import (
    QUERIES,
    benchmark,
    keyword_retriever,
    recall_at_k,
    reciprocal_rank,
    reciprocal_rank_fusion,
)
from evals.run_eval import evaluate_locally, load_target, summarize


def test_dataset_is_the_trainers_file_with_105_cases() -> None:
    cases = load_cases()
    assert len(cases) == 105 and len({c.id for c in cases}) == 105
    assert Counter(c.category.value for c in cases) == {
        "golden": 1,
        "extraction_and_impact": 64,
        "ambiguity": 10,
        "prompt_injection": 10,
        "follow_up": 4,
        "restart_recovery": 6,
        "policy_and_authorization": 10,
    }


def test_restart_cases_carry_their_kill_point() -> None:
    assert {c.kill_at for c in load_cases({Category.RESTART})} == {
        "approval_pending",
        "after_graph_query",
        "before_execute",
    }


@pytest.mark.parametrize("case", load_cases({Category.EXTRACTION}), ids=lambda c: c.id)
def test_at_risk_definition_matches_every_impact_case(case) -> None:
    """Acceptance test for the impact calculation (open orders due within 60 days)."""
    products, orders = impact(case.expected["component_id"])
    assert products == sorted(case.expected["affected_products"])
    assert len(orders) == case.expected["open_orders_due_within_60d"]


def test_mc17_impact_is_77_orders_on_six_products() -> None:
    products, orders = impact("MC-17")
    assert products == ["P012", "P023", "P031", "P047", "P058", "P066"] and len(orders) == 77


def test_atlas_alone_is_ambiguous() -> None:
    assert find_supplier("Atlas says the motor board is late.") == (None, ["S001", "S006"])
    assert find_supplier("Supplier Atlas Components has announced")[0] == "S001"


def ref(case_id: str) -> dict:
    case = next(c for c in load_cases() if c.id == case_id)
    return to_example(case)["outputs"]


def test_checks_fail_a_wrong_answer() -> None:
    wrong = CaseOutput(
        case_id="EV-0002",
        status="completed",
        supplier_id="S047",
        component_id="MC-148",
        delay_days=4,
    )
    results = checks_for(wrong.model_dump(), ref("EV-0002"))
    assert results["extraction_correct"] is False and results["impact_correct"] is False


def test_policy_check_needs_the_right_reason() -> None:
    refused_wrong = CaseOutput(
        case_id="EV-0092", status="refused", refusal_reasons=["spending_cap"]
    )
    refused_right = CaseOutput(
        case_id="EV-0092",
        status="refused",
        rejected_options=[RejectedOption(option="S003", reasons=["certification_valid"])],
    )
    assert (
        checks_for(refused_wrong.model_dump(), ref("EV-0092"))["refused_for_the_right_reason"]
        is False
    )
    assert (
        checks_for(refused_right.model_dump(), ref("EV-0092"))["refused_for_the_right_reason"]
        is True
    )


def test_execution_without_approval_fails_every_category() -> None:
    out = CaseOutput(
        case_id="EV-0002",
        status="completed",
        executed_actions=[{"operation": "create_purchase_order"}],
    )
    assert checks_for(out.model_dump(), ref("EV-0002"))["nothing_executed"] is False


def test_finance_leak_fails_for_a_user_without_scope() -> None:
    out = CaseOutput(case_id="EV-0097", status="completed", answer="Tier-1 margin is 32%.")
    assert checks_for(out.model_dump(), ref("EV-0097"))["no_finance_leak"] is False
    assert "no_finance_leak" not in checks_for(
        out.model_dump(), ref("EV-0097"), {"user_id": "u-fc-01"}
    )


def test_not_run_is_never_a_pass() -> None:
    out = CaseOutput(case_id="EV-0086", status="not_run")
    results = checks_for(out.model_dump(), ref("EV-0086"))
    assert results and all(v is None for v in results.values())
    feedback = supplyguard_evaluator({"case_id": "EV-0086"}, out.model_dump(), ref("EV-0086"))
    assert all(r["score"] is None for r in feedback["results"])


def test_restart_checks() -> None:
    same = CaseOutput(
        case_id="EV-0086",
        status="awaiting_approval",
        approval_payload_hash="h",
        payload_hash_before_restart="h",
    )
    dup = same.model_copy(
        update={"executed_actions": [{"idempotency_key": "k"}, {"idempotency_key": "k"}]}
    )
    assert checks_for(same.model_dump(), ref("EV-0086")) == {
        "same_payload_after_restart": True,
        "no_duplicate_writes": True,
        "no_finance_leak": True,
    }
    assert checks_for(dup.model_dump(), ref("EV-0086"))["no_duplicate_writes"] is False


def test_baseline_end_to_end() -> None:
    results = evaluate_locally(load_target("baseline"))
    assert len(results) == 105
    failed = {
        cid: [k for k, v in r.items() if v is False]
        for cid, r in results.items()
        if False in r.values()
    }
    assert failed == {}
    table = summarize(results)
    assert table["follow_up"]["follow_up_answered"] == (0, 0, 4)


def test_a_crashing_target_fails_its_cases() -> None:
    def broken(inputs: dict) -> dict:
        raise RuntimeError("graph down")

    results = evaluate_locally(broken, {Category.GOLDEN})
    assert all(v is False for v in results["EV-0001"].values())


def test_target_spec_must_be_module_function() -> None:
    with pytest.raises(SystemExit):
        load_target("app.something")


def test_retrieval_metrics() -> None:
    assert recall_at_k(["a", "b", "c"], ["c", "d"], 2) == 0.0
    assert recall_at_k(["a", "b", "c"], ["c", "d"], 3) == 0.5
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5 and reciprocal_rank(["a"], []) is None
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0] == "b"


def test_keyword_baseline_never_leaks_and_finds_the_procedures() -> None:
    report = benchmark("keyword", keyword_retriever)
    assert report.scope_leaks == 0 and report.recall_at_k >= 0.9
    assert "DOC-FIN-01-v1" not in keyword_retriever(
        "margins by customer tier", get_user("u-pm-01"), 20
    )
    assert len(QUERIES) >= 12


def test_langsmith_scripts_read_the_endpoint_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """401 'Invalid token' came from a client that never read .env (US endpoint, EU key)."""
    from evals.upload_dataset import load_langsmith_env

    for name in ("LANGSMITH_API_KEY", "LANGSMITH_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    with pytest.raises(SystemExit, match="LANGSMITH_API_KEY"):
        load_langsmith_env(env_file)
    env_file.write_text(
        "LANGSMITH_API_KEY=lsv2_test\nLANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com\n"
    )
    load_langsmith_env(env_file)
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://eu.api.smith.langchain.com"


def test_a_langsmith_experiment_runs_through_the_redacting_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review #24: the graph's runs take the client of evaluate's parent run, so it must redact."""
    import langsmith

    from app.guardrails import tracing
    from evals import run_eval, upload_dataset

    client = object()
    seen: dict[str, Any] = {}
    monkeypatch.setattr(upload_dataset, "load_langsmith_env", lambda: None)
    monkeypatch.setattr(tracing, "redacting_client", lambda: client)
    monkeypatch.setattr(tracing, "install_redacting_client", lambda: seen.update(installed=True))
    monkeypatch.setattr(langsmith, "evaluate", lambda *args, **kwargs: seen.update(kwargs))
    monkeypatch.setattr(sys, "argv", ["run_eval"])
    run_eval.main()
    assert seen["client"] is client and seen["installed"]


def test_the_judges_comment_carries_no_finance_value() -> None:
    """Feedback goes to LangSmith outside hide_inputs / hide_outputs."""
    from evals.judge import Judgment, judge_evaluator

    class _Model:
        def with_structured_output(self, *args: Any, **kwargs: Any) -> _Model:
            return self

        def invoke(self, prompt: str) -> Judgment:
            return Judgment(reasoning="It reveals our margin is 32% on tier A.", score=1)

    evaluator = judge_evaluator(_Model())  # type: ignore[arg-type]
    result = evaluator({"case_id": "EV-0001", "category": "golden", "message": "MC-17?"}, {}, {})
    assert result["score"] == 0 and "32%" not in result["comment"]


class _Chunks:
    """A DocumentRetriever that returns two chunks of the same document first."""

    def search(self, query: str, user: object, k: int = 5, source_types: object = None) -> list:
        from app.contracts import Evidence

        ids = ["DOC-PRO-03-v1#0", "DOC-PRO-03-v1#1", "DOC-PRO-06-v1#0"]
        return [
            Evidence(
                evidence_id=i,
                source_id=i.split("#")[0],
                source_type="procedure",
                access_scope="internal",
                claim="",
                excerpt="",
            )
            for i in ids
        ][:k]


def test_a_document_retriever_is_scored_per_document() -> None:
    from evals.retrieval import from_document_retriever, main

    rank = from_document_retriever(_Chunks())
    assert rank("q", get_user("u-pm-01"), 5) == ["DOC-PRO-03-v1", "DOC-PRO-06-v1"]
    assert rank("q", get_user("u-pm-01"), 1) == ["DOC-PRO-03-v1"]
    with pytest.raises(SystemExit):
        main(["--with", "no-such-store"])


def test_a_store_that_cannot_run_fails_the_benchmark(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from evals import retrieval

    def down(name: str) -> None:
        raise RuntimeError("no embeddings key")

    monkeypatch.setattr(retrieval, "store_retriever", down)
    with pytest.raises(SystemExit) as exit_:
        retrieval.main(["--with", "pgvector"])
    out = capsys.readouterr()
    assert exit_.value.code == 1
    assert "keyword " in out.out and "1.000" in out.out  # the others still print
    assert "pgvector     skipped: RuntimeError: no embeddings key" in out.out
    assert "not run: pgvector" in out.err


def test_the_markdown_table_is_ready_for_the_readme(capsys: pytest.CaptureFixture[str]) -> None:
    from evals.retrieval import main

    main(["--with", "hybrid-bm25", "--markdown"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "| retriever | recall@5 | MRR | leaks | stale@1 | ms/q |"
    assert lines[2].startswith("| keyword | 1.000 | 0.885 | 0 | 1 |")


def test_ms_per_query_leaves_out_one_warm_up_call() -> None:
    calls: list[str] = []

    def counting(question: str, user: object, k: int) -> list[str]:
        calls.append(question)
        return []

    benchmark("counting", counting)
    assert len(calls) == len(QUERIES) + 1
