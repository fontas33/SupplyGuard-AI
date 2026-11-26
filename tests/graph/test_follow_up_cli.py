"""app/graph/follow_up_cli.py: the demo's fallback for the follow-ups, on the FakeBridge.

The CLI has no logic of its own: parse_follow_up for the phrase, bridge.follow_up for the answer
(access, finance scope). No LLM, no network, no Postgres.
"""

from __future__ import annotations

import pytest
from markers import needs_support_data

from app.contracts import Approval, Question
from app.fakes import FakeBridge, load_users
from app.graph.follow_up import parse_follow_up
from app.graph.follow_up_cli import BAD_INPUT, OK, PHRASES, REFUSED, main
from evals.dataset import Category, load_cases

pytestmark = needs_support_data

PM = load_users()["u-pm-01"]
CASE = "C-CLI-1"


def bridge_with_a_card() -> FakeBridge:
    bridge = FakeBridge()
    assert isinstance(bridge.start(PM, CASE, "Atlas says MC-17 is 12 days late"), Question)
    assert isinstance(bridge.answer(PM, CASE, {"supplier_id": "S001"}), Approval)
    return bridge


def run(argv: list[str], bridge: FakeBridge) -> int:
    return main(argv, bridge=lambda: bridge)


def test_the_phrases_are_the_eval_phrases() -> None:
    """Word for word EV-0082..0085, and each one is recognised by the UI's parser."""
    dataset = {c.message for c in load_cases({Category.FOLLOW_UP})}
    assert set(PHRASES) == dataset
    assert all(parse_follow_up(p) is not None for p in PHRASES)


def test_a_phrase_gets_the_bridge_answer(capsys: pytest.CaptureFixture[str]) -> None:
    bridge = bridge_with_a_card()
    code = run(["--user", "u-pm-01", "--case", CASE, PHRASES[0]], bridge)
    out = capsys.readouterr().out
    assert code == OK
    expected = bridge.follow_up(PM, CASE, parse_follow_up(PHRASES[0]).kind, supplier="Helios")  # type: ignore[union-attr]
    assert out.startswith(f"[{expected.status}] {expected.text}")


def test_resume_needs_no_case(capsys: pytest.CaptureFixture[str]) -> None:
    code = run(["--user", "u-pm-01", PHRASES[3]], bridge_with_a_card())
    assert code == OK
    assert CASE in capsys.readouterr().out


def test_an_unknown_phrase_lists_the_four(capsys: pytest.CaptureFixture[str]) -> None:
    code = run(["--user", "u-pm-01", "--case", CASE, "Why is the sky blue?"], bridge_with_a_card())
    err = capsys.readouterr().err
    assert code == BAD_INPUT
    assert all(p in err for p in PHRASES)


def test_a_user_without_access_gets_not_available(capsys: pytest.CaptureFixture[str]) -> None:
    """The analyst may not see the PM's case: the same answer as in the UI."""
    code = run(["--user", "u-an-01", "--case", CASE, PHRASES[0]], bridge_with_a_card())
    assert code == REFUSED
    assert "is not available" in capsys.readouterr().err


def test_an_unknown_case_is_not_available(capsys: pytest.CaptureFixture[str]) -> None:
    code = run(["--user", "u-pm-01", "--case", "C-NOPE", PHRASES[1]], bridge_with_a_card())
    assert code == REFUSED
    assert "is not available" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--user", "u-nobody", "--case", CASE, PHRASES[0]],  # unknown user
        ["--user", "u-pm-01", PHRASES[0]],  # a case question without --case
    ],
    ids=["unknown-user", "no-case"],
)
def test_bad_input_never_reaches_the_bridge(argv: list[str]) -> None:
    def no_bridge() -> FakeBridge:
        raise AssertionError("the bridge must not be built for bad input")

    assert main(argv, bridge=no_bridge) == BAD_INPUT


def test_user_is_required() -> None:
    with pytest.raises(SystemExit):
        run(["--case", CASE, PHRASES[0]], bridge_with_a_card())
