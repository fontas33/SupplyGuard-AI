"""The chat on the real WorkflowBridge (real graph, fake tools and model, in-memory checkpoints)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import openai
import pytest
from graph.helpers import ATLAS_12, Rig, extract
from graph.test_model_errors import REQUEST, failing, no_wait_between_retries  # noqa: F401
from markers import needs_support_data

from app.graph.bridge import WorkflowBridge
from app.ui import bridge as ui_bridge
from app.ui import main
from ui_test.test_ui_chat import FC, PM, Chat, chat_on

pytestmark = needs_support_data

TEXT = "Atlas says MC-17 is 12 days late"
GOLDEN_TEXT = "Atlas Components says MC-17 is 12 days late"


def real_chat(**fields: Any) -> Iterator[Chat]:
    rig = Rig()
    rig.build(extract(**{**ATLAS_12, **fields}))
    bridge = WorkflowBridge(rig.app, rig.store, read=rig.reader())  # as WorkflowBridge.real()
    with chat_on(Chat(bridge)) as state:
        yield state


@pytest.fixture
def chat() -> Iterator[Chat]:
    yield from real_chat()


@pytest.fixture
def chat_without_delay() -> Iterator[Chat]:
    yield from real_chat(supplier_text="S001", delay_days=None)


@pytest.fixture
def chat_after_a_model_error() -> Iterator[Chat]:
    """Azure does not answer the first message, then answers; case ids case-1, case-2."""
    rig = Rig()
    bridge = WorkflowBridge(
        rig.build(failing(openai.APIConnectionError(request=REQUEST))), rig.store
    )
    with (
        chat_on(Chat(bridge)) as state,
        patch.object(main, "new_case_id", side_effect=["case-1", "case-2"]),
    ):
        state.say(GOLDEN_TEXT)
        assert "did not answer" in state.last["content"]
        yield state


def test_the_same_message_after_a_model_error_continues_the_same_case(
    chat_after_a_model_error: Chat,
) -> None:
    chat = chat_after_a_model_error

    chat.say(GOLDEN_TEXT)

    assert "Proposed action" in chat.last["content"]
    assert chat.session[main.CASE_ID_KEY] == "case-1"


def test_another_message_after_a_model_error_starts_a_new_case(
    chat_after_a_model_error: Chat,
) -> None:
    chat = chat_after_a_model_error

    chat.say(f"{GOLDEN_TEXT} today")

    assert "Proposed action" in chat.last["content"]
    assert chat.session[main.CASE_ID_KEY] == "case-2"


def test_get_bridge_is_the_real_bridge_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    monkeypatch.delenv("SUPPLYGUARD_BRIDGE", raising=False)
    ui_bridge.get_bridge.cache_clear()
    try:
        with patch.object(WorkflowBridge, "real", return_value=sentinel):
            assert ui_bridge.get_bridge() is sentinel
        ui_bridge.get_bridge.cache_clear()
        monkeypatch.setenv("SUPPLYGUARD_BRIDGE", "fake")
        assert type(ui_bridge.get_bridge()).__name__ == "FakeBridge"
    finally:
        ui_bridge.get_bridge.cache_clear()


def test_two_roles_approve_and_the_plan_is_executed(chat: Chat) -> None:
    chat.say(TEXT)
    chat.press("answer_supplier", **chat.buttons[0].payload)
    assert "Proposed action" in chat.last["content"]
    case_id = chat.session[main.CASE_ID_KEY]

    chat.press("approve", **next(b for b in chat.buttons if b.name == "approve").payload)
    assert "Waiting for approval by" in chat.last["content"]

    chat.user = FC
    chat.press("resume_case", case_id=case_id)
    chat.press("approve", **next(b for b in chat.buttons if b.name == "approve").payload)

    assert chat.last["content"].startswith("**Executed.**")
    assert chat.session[main.CASE_ID_KEY] is None

    chat.user = PM
    chat.say("/cases")
    assert "**Your cases**" in chat.last["content"]
    chat.press("explain_case", case_id=case_id)
    assert "What I did in this case" in chat.last["content"]


def test_dont_know_twice_ends_in_a_clean_refusal(chat: Chat) -> None:
    chat.say(TEXT)
    for _ in range(2):
        unknown = next(b for b in chat.buttons if b.name == "answer_unknown")
        chat.press("answer_unknown", **unknown.payload)

    assert chat.session[main.CASE_ID_KEY] is None
    assert "Refused" in chat.last["content"] or "refused" in chat.last["content"].lower()


def test_a_typed_delay_answers_the_question(chat_without_delay: Chat) -> None:
    chat = chat_without_delay
    chat.say("Supplier S001 is late with MC-17")
    assert "delay" in chat.last["content"].lower()
    assert [b.name for b in chat.buttons] == ["answer_unknown"]

    chat.say("12")

    assert "Proposed action" in chat.last["content"]


def test_a_follow_up_answers_on_the_open_card_and_changes_nothing(chat: Chat) -> None:
    chat.say(TEXT)
    chat.press("answer_supplier", **chat.buttons[0].payload)
    case_id = chat.session[main.CASE_ID_KEY]
    card = chat.bridge.get_pending(PM, case_id).card

    chat.say("Why did you reject Supplier Helios?")

    assert "lead time 21 days" in chat.last["content"]
    assert chat.session[main.CASE_ID_KEY] == case_id
    assert chat.bridge.get_pending(PM, case_id).card.payload_hash == card.payload_hash


def test_a_workflow_that_cannot_start_is_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SUPPLYGUARD_BRIDGE", raising=False)
    ui_bridge.get_bridge.cache_clear()
    try:
        with patch.object(WorkflowBridge, "real", side_effect=RuntimeError("Missing key")):
            with pytest.raises(ui_bridge.WorkflowUnavailable, match=".env"):
                ui_bridge.get_bridge()
    finally:
        ui_bridge.get_bridge.cache_clear()
