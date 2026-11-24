"""A scripted chat model for agent tests: no network, the tool calls are given up front."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedModel(GenericFakeChatModel):
    """GenericFakeChatModel that accepts bind_tools (create_agent calls it)."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedModel:
        return self


def scripted(*turns: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(turns))


def call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}
