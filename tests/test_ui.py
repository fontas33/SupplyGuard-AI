import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID

import pytest

from app.ui import main, quick_replies

USER = SimpleNamespace(name="Test User")


class FakeUserSession(dict[str, object]):
    def set(self, key: str, value: object) -> None:
        self[key] = value


def test_chat_start_creates_one_thread_id_per_session() -> None:
    session = FakeUserSession()
    thread_uuid = UUID("00000000-0000-0000-0000-000000000001")
    with (
        patch.object(main.cl, "Message") as message,
        patch.object(main.cl, "user_session", session),
        patch.object(main, "uuid4", return_value=thread_uuid) as create_uuid,
        patch.object(main, "get_authenticated_user_context", return_value=USER),
    ):
        message.return_value.send = AsyncMock()
        asyncio.run(main.start())
        asyncio.run(main.start())

    assert session[main.THREAD_ID_KEY] == str(thread_uuid)
    create_uuid.assert_called_once()
    assert message.return_value.send.await_count == 2
    assert message.call_args_list[0].kwargs["content"] == f"Hello, Test User.\n\n{main.WELCOME}"


def test_incoming_message_preserves_the_chat_thread_id() -> None:
    session = FakeUserSession()
    thread_uuid = UUID("00000000-0000-0000-0000-000000000002")
    incoming = Mock(spec=main.cl.Message, content="Hi, Atlas Components has a delay")
    with (
        patch.object(main.cl, "Message") as message,
        patch.object(main.cl, "user_session", session),
        patch.object(main, "uuid4", return_value=thread_uuid) as create_uuid,
        patch.object(main, "get_authenticated_user_context", return_value=USER),
    ):
        message.return_value.send = AsyncMock()
        asyncio.run(main.on_message(incoming))
        thread_id = session[main.THREAD_ID_KEY]

    assert thread_id == str(thread_uuid)
    assert message.call_args.kwargs["content"] == (
        "Received. The investigation workflow is not connected yet, so no case has been started."
    )
    create_uuid.assert_called_once()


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
