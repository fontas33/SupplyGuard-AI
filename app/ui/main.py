"""
SupplyGuard AI Chainlit UI. Owner: Interface.

Run from the project root:  uv run python -m chainlit run app/ui/main.py -w

A placeholder so `docker compose up` has an app to start. Interface replaces it with the
real chat (incident case, progress, evidence, approval) on top of the workflow.
"""

from __future__ import annotations

from uuid import uuid4

import chainlit as cl

from app.ui.auth import get_authenticated_user_context
from app.ui.quick_replies import quick_reply

THREAD_ID_KEY = "supplyguard_thread_id"

WELCOME = (
    "Welcome to **SupplyGuard AI**.\n\n"
    "I help procurement and operations teams understand supply disruptions, identify at-risk "
    "customer commitments, and compare evidence-backed recovery options.\n\n"
    "Describe what happened. If you know them, include the supplier, component, expected delay, "
    "and spending limit.\n\n"
    "People approve every action; no purchase order is created without approval.\n\n"
    "_The investigation workflow is not connected yet, so I can't investigate cases in this build._"
)


def ensure_thread_id() -> str:
    """Create one workflow thread ID per Chainlit chat session."""
    thread_id = cl.user_session.get(THREAD_ID_KEY)
    if not isinstance(thread_id, str) or not thread_id:
        thread_id = str(uuid4())
        cl.user_session.set(THREAD_ID_KEY, thread_id)
    return thread_id


@cl.on_chat_start
async def start() -> None:
    user = get_authenticated_user_context()
    ensure_thread_id()
    await cl.Message(content=f"Hello, {user.name}.\n\n{WELCOME}").send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    get_authenticated_user_context()
    ensure_thread_id()
    reply = quick_reply(message.content)
    if reply is not None:
        await cl.Message(content=reply).send()
        return
    await cl.Message(
        content=(
            "Received. The investigation workflow is not connected yet, "
            "so no case has been started."
        )
    ).send()
