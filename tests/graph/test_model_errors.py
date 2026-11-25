"""S5-fix: Azure did not answer (connection, timeout, 429, 5xx) is TEMPORARY, not a bug.

Before: openai.APIConnectionError (langchain_openai wraps it as OpenAIConnectionError) in intake or
investigate fell into "stopped on a bug" and the case was failed (eval run 25/11). Now
(choice A, no contract change): BridgeError "press again", the case stays at its checkpoint,
and start() with the same case_id, user and message continues it. A wrong key, deployment or
request (Authentication / NotFound / BadRequest) is still a bug: failed.
"""

from __future__ import annotations

from typing import Any

import httpx2  # what the installed openai builds its errors with (not httpx)
import openai
import pytest
from langchain_openai.chat_models.base import OpenAIConnectionError, OpenAITimeoutError
from markers import needs_support_data

from app.contracts import Approval, BridgeError
from app.fakes import FakeExtractModel, fake_extract_model, load_users
from app.graph.bridge import WorkflowBridge
from app.graph.errors import MODEL_ERRORS, TOOL_ERRORS
from app.graph.intake import MAX_ATTEMPTS, IntakeNode
from graph.helpers import ATLAS_12, Rig

pytestmark = needs_support_data

USERS = load_users()
PM, FC = USERS["u-pm-01"], USERS["u-fc-01"]
TEXT = "Atlas Components says MC-17 is 12 days late"
GOLDEN = {**ATLAS_12, "supplier_text": "Atlas Components"}  # one supplier: a card, no question
REQUEST = httpx2.Request("POST", "https://example.invalid/chat")


def status(cls: type[openai.APIStatusError], code: int) -> openai.APIStatusError:
    return cls("no", response=httpx2.Response(code, request=REQUEST), body=None)


TEMPORARY = [
    openai.APIConnectionError(request=REQUEST),
    openai.APITimeoutError(request=REQUEST),
    OpenAIConnectionError(message="Connection error.", request=REQUEST),  # what the eval saw
    OpenAITimeoutError(request=REQUEST),
    status(openai.RateLimitError, 429),
    status(openai.InternalServerError, 500),
]
CONFIGURATION = [
    status(openai.AuthenticationError, 401),
    status(openai.NotFoundError, 404),
    status(openai.BadRequestError, 400),
]


@pytest.fixture(autouse=True)
def no_wait_between_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Intake's real retries (MAX_ATTEMPTS), without the seconds of backoff between them."""
    real = IntakeNode.__init__

    def init(self: IntakeNode, model: Any, *, wait_between_retries: bool = True) -> None:
        real(self, model, wait_between_retries=False)

    monkeypatch.setattr(IntakeNode, "__init__", init)


def failing(error: Exception, times: int = MAX_ATTEMPTS) -> FakeExtractModel:
    """Intake's model: the first `times` calls raise `error`, the next one answers GOLDEN.
    MAX_ATTEMPTS = intake's own retries are used up, so the error reaches the bridge."""
    model = fake_extract_model(**GOLDEN)
    model.errors.extend([error] * times)
    return model


def bridge_with(model: FakeExtractModel, rig: Rig | None = None) -> tuple[WorkflowBridge, Rig]:
    rig = rig or Rig()
    return WorkflowBridge(rig.build(model), rig.store), rig


# --- the lists, against the installed library (rule 107) --------------------------------------


@pytest.mark.parametrize("error", TEMPORARY, ids=lambda e: type(e).__name__)
def test_a_temporary_provider_error_is_a_model_error(error: Exception) -> None:
    assert isinstance(error, MODEL_ERRORS)
    assert not isinstance(error, TOOL_ERRORS)  # no Retry CARD before there is a card


@pytest.mark.parametrize("error", CONFIGURATION, ids=lambda e: type(e).__name__)
def test_a_configuration_error_is_not_a_model_error(error: Exception) -> None:
    assert not isinstance(error, MODEL_ERRORS)


# --- intake ------------------------------------------------------------------------------------


@pytest.mark.parametrize("error", TEMPORARY, ids=lambda e: type(e).__name__)
def test_azure_down_in_intake_is_press_again_not_failed(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    model = failing(error)
    bridge, rig = bridge_with(model)
    with pytest.raises(BridgeError, match="did not answer") as info:
        bridge.start(PM, "M-1", TEXT)
    assert "press again" in (info.value.hint or "")
    assert "stopped on a bug" not in caplog.text
    assert (
        bridge.graph.get_state({"configurable": {"thread_id": "M-1"}}).values.get("ending") is None
    )  # not failed: kept at its checkpoint
    assert "M-1" not in rig.store.cases

    again = bridge.start(PM, "M-1", TEXT)  # press again: SAME case_id, continues
    assert isinstance(again, Approval)
    assert again.case_id == "M-1"
    assert len(model.seen) == MAX_ATTEMPTS + 1  # the failed calls, then ONE answer


@pytest.mark.parametrize("error", CONFIGURATION, ids=lambda e: type(e).__name__)
def test_a_configuration_error_in_intake_is_still_a_bug(error: Exception) -> None:
    model = failing(error, times=1)
    bridge, _ = bridge_with(model)
    with pytest.raises(BridgeError, match=f"internal error \\({type(error).__name__}\\)"):
        bridge.start(PM, "M-2", TEXT)
    assert len(model.seen) == 1  # not retried by intake either: pressing again repeats it
    assert bridge.explain(PM, "M-2").status == "failed"
    with pytest.raises(BridgeError, match="not available"):  # a failed case is not continued
        bridge.start(PM, "M-2", TEXT)


@pytest.mark.parametrize(
    ("user", "text"),
    [(FC, TEXT), (PM, "Borealis says MC-17 is 3 days late")],
    ids=["another user", "another message"],
)
def test_only_the_same_user_with_the_same_message_continues(user: Any, text: str) -> None:
    bridge, _ = bridge_with(failing(openai.APIConnectionError(request=REQUEST)))
    with pytest.raises(BridgeError, match="did not answer"):
        bridge.start(PM, "M-3", TEXT)
    with pytest.raises(BridgeError, match="not available"):
        bridge.start(user, "M-3", text)


# --- investigate (the embeddings call: same provider errors) ----------------------------------


def test_azure_down_in_investigate_continues_on_the_same_case(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """investigate's document search embeds the query on Azure: the same errors there."""
    rig = Rig()
    real = rig.retriever.search
    calls: list[str] = []

    def search(query: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(query)
        if len(calls) == 1:
            raise OpenAIConnectionError(message="Connection error.", request=REQUEST)
        return real(query, *args, **kwargs)

    rig.retriever.search = search  # type: ignore[method-assign]
    bridge, _ = bridge_with(fake_extract_model(**GOLDEN), rig)
    with pytest.raises(BridgeError, match="did not answer"):
        bridge.start(PM, "M-4", TEXT)
    assert "stopped on a bug" not in caplog.text
    cut = rig.store.cases["M-4"]  # investigate creates the case row first: in "my cases"
    assert (cut.status, cut.waiting_for) == ("open", None)  # with nothing to press (DEMO.md §5)
    pending = bridge.get_pending(PM, "M-4")  # investigate has no LLM: continued, same case
    assert isinstance(pending, Approval)
    assert pending.case_id == "M-4"
