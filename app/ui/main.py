"""
SupplyGuard AI Chainlit UI. Owner: Interface.

Run from the project root:  uv run chainlit run app/ui/main.py -w

A placeholder so `docker compose up` has an app to start. Interface replaces it with the
real chat (incident case, progress, evidence, approval) on top of the workflow.
"""

from __future__ import annotations

from uuid import uuid4

import chainlit as cl

from app.ui.quick_replies import quick_reply

THREAD_ID_KEY = "supplyguard_thread_id"

WELCOME = (
    "Welcome to **SupplyGuard AI**.\n\n"
    "Describe a supply disruption, for example: *Supplier Atlas Components has announced a "
    "12-day delay for component MC-17.*\n\n"
    "_The investigation workflow is not connected yet: this is the platform placeholder._"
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
    ensure_thread_id()
    await cl.Message(content=WELCOME).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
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
