"""Authentication behavior for the Chainlit interface."""

import asyncio
from collections.abc import Iterator

import pytest
from argon2 import PasswordHasher
from pg_schema import own_schema

from app.config import get_pg_connection
from app.guardrails.access import load_users
from app.ui.auth import (
    _ensure_auth_schema,
    authenticate_user,
    password_auth_callback,
    set_user_password,
    users_by_login_name,
    verify_credentials,
)

PASSWORD = "correct horse battery staple"


def test_login_requires_an_existing_user_and_matching_password() -> None:
    users = load_users()
    user = users["u-pm-01"]
    password_hash = PasswordHasher().hash("correct horse battery staple")

    assert users_by_login_name()["maria keller"] == user
    assert (
        verify_credentials(user.user_id, "correct horse battery staple", user, password_hash)
        == user
    )
    assert verify_credentials(user.user_id, "wrong password", user, password_hash) is None
    assert (
        verify_credentials("unknown-user", "correct horse battery staple", None, password_hash)
        is None
    )
    assert verify_credentials(user.user_id, "any password", user, None) is None


@pytest.fixture(scope="module")
def auth_schema() -> Iterator[None]:
    with own_schema("test_ui_auth"):  # never the app's credentials (tests/pg_schema.py)
        _ensure_auth_schema.cache_clear()  # the new schema has no table yet
        yield
    _ensure_auth_schema.cache_clear()


def _stored_hash(user_id: str) -> str | None:
    with get_pg_connection() as conn:
        row = conn.execute(
            "SELECT password_hash FROM ui_auth_credentials WHERE user_id = %s", (user_id,)
        ).fetchone()
    return row[0] if row else None


@pytest.mark.db
def test_set_user_password_stores_a_hash_not_the_password(auth_schema: None) -> None:
    set_user_password("u-pm-01", PASSWORD)

    stored = _stored_hash("u-pm-01")
    assert stored is not None
    assert stored != PASSWORD
    assert stored.startswith("$argon2id$")
    assert PasswordHasher().verify(stored, PASSWORD)


@pytest.mark.db
def test_set_user_password_rejects_unknown_user_and_short_password(auth_schema: None) -> None:
    with pytest.raises(ValueError, match="Unknown user_id"):
        set_user_password("unknown-user", PASSWORD)
    with pytest.raises(ValueError, match="between 12"):
        set_user_password("u-an-01", "short")

    assert _stored_hash("unknown-user") is None
    assert _stored_hash("u-an-01") is None


@pytest.mark.db
def test_authenticate_user_matches_the_name_case_insensitively(auth_schema: None) -> None:
    set_user_password("u-pm-01", PASSWORD)
    user = load_users()["u-pm-01"]

    assert authenticate_user(user.name, PASSWORD) == user
    assert authenticate_user(f"  {user.name.upper()} ", PASSWORD) == user
    assert authenticate_user(user.name, "wrong password!!") is None
    assert authenticate_user("Nobody Atall", PASSWORD) is None


@pytest.mark.db
def test_callback_uses_the_user_id_as_the_chainlit_identifier(auth_schema: None) -> None:
    set_user_password("u-pm-01", PASSWORD)
    user = load_users()["u-pm-01"]

    signed_in = asyncio.run(password_auth_callback(user.name.lower(), PASSWORD))

    assert signed_in is not None
    assert signed_in.identifier == "u-pm-01"
    assert signed_in.display_name == user.name
    assert asyncio.run(password_auth_callback(user.name, "wrong password!!")) is None
