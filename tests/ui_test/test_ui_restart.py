"""The chat after a restart, on the REAL Postgres: the waiting case comes back from the checkpoint.

Same setup as tests/graph/test_restart_postgres.py: a "process" is a new WorkflowBridge on the
same Postgres (new checkpointer, new tool objects). A fake extract model, so no Azure keys.
"""

from __future__ import annotations

import asyncio

import pytest
from graph.test_restart_postgres import World, mcp_url, schema, world  # noqa: F401
from markers import needs_support_data

from app.contracts import UserContext
from app.ui import main
from ui_test.test_ui_chat import FC, PM, Chat, chat_on

pytestmark = [needs_support_data, pytest.mark.db]

TEXT = "Atlas says MC-17 is 12 days late"


def waiting_message(chat: Chat, user: UserContext) -> dict[str, object] | None:
    """Open a chat for the user and return the 'waiting for you' message, if any."""
    chat.user = user
    chat.session.clear()
    chat.sent.clear()
    asyncio.run(main.start())
    return next((m for m in chat.sent if "waiting for you" in m["content"]), None)


def test_after_a_restart_the_next_role_finds_the_case_and_finishes_it(world: World) -> None:  # noqa: F811
    with chat_on(Chat(world.process())) as before:
        before.say(TEXT)
        world.case_id = str(before.session[main.CASE_ID_KEY])
        before.press("approve", **next(b for b in before.buttons if b.name == "approve").payload)
        assert "Waiting for approval by" in before.last["content"]

    with chat_on(Chat(world.process())) as after:  # restart: a new process, same Postgres
        assert waiting_message(after, PM) is None  # it is not the PM's turn any more

        found = waiting_message(after, FC)
        assert found is not None
        after.press("resume_case", case_id=world.case_id)
        assert "Proposed action" in after.last["content"]
        after.press("approve", **next(b for b in after.buttons if b.name == "approve").payload)

        assert after.last["content"].startswith("**Executed.**")
    assert len(world.executed_keys()) == 4
