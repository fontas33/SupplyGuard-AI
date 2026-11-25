import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from chainlit import data as chainlit_data

from app.ui import main, quick_replies

USER = SimpleNamespace(name="Test User")


class FakeUserSession(dict[str, object]):
    def set(self, key: str, value: object) -> None:
        self[key] = value


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello", "Hello! How can I help you investigate a supply-chain disruption?"),
        ("Hi!", "Hi! How can I help you investigate a supply-chain disruption?"),
        ("thanks", "You're welcome! Send another supply disruption whenever you're ready."),
        ("Thank you.", "You're welcome! Send another supply disruption whenever you're ready."),
    ],
)
def test_standalone_greetings_and_thanks_get_fixed_replies(text: str, expected: str) -> None:
    assert quick_replies.quick_reply(text) == expected


def test_greeting_with_a_disruption_is_not_a_quick_reply() -> None:
    assert quick_replies.quick_reply("Hi, Atlas Components has a delay") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("help", quick_replies.HELP_REPLY),
        ("/help", quick_replies.HELP_REPLY),
        ("What can you do?", quick_replies.HELP_REPLY),
        ("", quick_replies.EMPTY_REPLY),
        (" \n\t ", quick_replies.EMPTY_REPLY),
    ],
)
def test_help_and_empty_messages_get_fixed_replies(text: str, expected: str) -> None:
    assert quick_replies.quick_reply(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("help", quick_replies.HELP_REPLY),
        ("", quick_replies.EMPTY_REPLY),
    ],
)
def test_chat_handler_sends_help_and_empty_replies(text: str, expected: str) -> None:
    incoming = Mock(spec=main.cl.Message, content=text)
    with (
        patch.object(main.cl, "Message") as message,
        patch.object(main.cl, "user_session", FakeUserSession()),
        patch.object(main, "get_authenticated_user_context", return_value=USER),
    ):
        message.return_value.send = AsyncMock()
        asyncio.run(main.on_message(incoming))

    message.return_value.send.assert_awaited_once()
    assert message.call_args.kwargs["content"] == expected


@pytest.mark.parametrize("text", ["yes", "no", "ok"])
def test_short_answers_are_not_quick_replies(text: str) -> None:
    assert quick_replies.quick_reply(text) is None


def test_chainlit_keeps_no_chat_history_even_with_a_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost:5432/db")
    monkeypatch.setattr(chainlit_data, "_data_layer", None)
    monkeypatch.setattr(chainlit_data, "_data_layer_initialized", False)

    assert chainlit_data.get_data_layer() is None
