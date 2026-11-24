"""
SupplyGuard AI Chainlit UI. Owner: Interface.

Run from the project root:  uv run chainlit run app/ui/main.py -w

A placeholder so `docker compose up` has an app to start. Interface replaces it with the
real chat (incident case, progress, evidence, approval) on top of the workflow.
"""

from __future__ import annotations

import chainlit as cl

WELCOME = (
    "Welcome to **SupplyGuard AI**.\n\n"
    "Describe a supply disruption, for example: *Supplier Atlas Components has announced a "
    "12-day delay for component MC-17.*\n\n"
    "_The investigation workflow is not connected yet: this is the platform placeholder._"
)


@cl.on_chat_start
async def start() -> None:
    await cl.Message(content=WELCOME).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    await cl.Message(content="Received. The workflow will answer here once it is connected.").send()
