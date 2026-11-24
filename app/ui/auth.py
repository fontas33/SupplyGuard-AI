"""Chainlit login and PostgreSQL-backed credentials for pre-provisioned users."""

from __future__ import annotations

import asyncio
import csv
from functools import cache
from pathlib import Path

import chainlit as cl
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from app.config import get_pg_connection
from app.contracts import UserContext

USERS_CSV = Path(__file__).resolve().parents[2] / "support-data" / "config" / "users.csv"
PASSWORD_MIN_LENGTH = 12
PASSWORD_MAX_LENGTH = 1024
AUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS ui_auth_credentials (
    user_id       text PRIMARY KEY,
    password_hash text NOT NULL,
    updated_at    timestamptz NOT NULL DEFAULT now()
);
"""

_hasher = PasswordHasher()
_dummy_password_hash = _hasher.hash("not-a-valid-supplyguard-login")


@cache
def users_by_id() -> dict[str, UserContext]:
    """Load the authoritative identity and access context from users.csv."""
    with USERS_CSV.open(newline="", encoding="utf-8") as handle:
        return {
            row["user_id"]: UserContext.from_users_csv(row)
            for row in csv.DictReader(handle)
        }


@cache
def users_by_login_name() -> dict[str, UserContext]:
    """Resolve CSV names case-insensitively; duplicate names are ambiguous and rejected."""
    users: dict[str, UserContext] = {}
    for user in users_by_id().values():
        login_name = user.name.strip().casefold()
        if login_name in users:
            raise ValueError(f"Duplicate login name in users.csv: {user.name}")
        users[login_name] = user
    return users


def _ensure_auth_schema() -> None:
    with get_pg_connection() as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('supplyguard-auth-setup'))")
        conn.execute(AUTH_SCHEMA)


def _read_password_hash(user_id: str) -> str | None:
    _ensure_auth_schema()
    with get_pg_connection() as conn:
        row = conn.execute(
            "SELECT password_hash FROM ui_auth_credentials WHERE user_id = %s",
            (user_id,),
        ).fetchone()
    return row[0] if row is not None else None


def verify_credentials(
    user_id: str,
    password: str,
    user: UserContext | None,
    password_hash: str | None,
) -> UserContext | None:
    """Return a known user's trusted context only when its stored password hash matches."""
    hash_to_check = password_hash or _dummy_password_hash
    try:
        password_matches: bool = _hasher.verify(hash_to_check, password)
    except (InvalidHashError, VerificationError):
        password_matches = False

    if user is None or password_hash is None or not password_matches:
        return None
    return user


def authenticate_user(login_name: str, password: str) -> UserContext | None:
    user = users_by_login_name().get(login_name.strip().casefold())
    password_hash = _read_password_hash(user.user_id if user else login_name)
    return verify_credentials(user.user_id if user else login_name, password, user, password_hash)


def set_user_password(user_id: str, password: str) -> None:
    """Set or replace a pre-provisioned user's password; never store the raw password."""
    if user_id not in users_by_id():
        raise ValueError(f"Unknown user_id: {user_id}")
    if not PASSWORD_MIN_LENGTH <= len(password) <= PASSWORD_MAX_LENGTH:
        raise ValueError(
            f"Password must be between {PASSWORD_MIN_LENGTH} and {PASSWORD_MAX_LENGTH} characters"
        )

    password_hash = _hasher.hash(password)
    _ensure_auth_schema()
    with get_pg_connection() as conn:
        conn.execute(
            """
            INSERT INTO ui_auth_credentials (user_id, password_hash)
            VALUES (%s, %s)
            ON CONFLICT (user_id) DO UPDATE
            SET password_hash = EXCLUDED.password_hash, updated_at = now()
            """,
            (user_id, password_hash),
        )


@cl.password_auth_callback
async def password_auth_callback(username: str, password: str) -> cl.User | None:
    """Authenticate by users.csv name and return Chainlit's signed-in user."""
    user = await asyncio.to_thread(authenticate_user, username, password)
    if user is None:
        return None

    return cl.User(
        identifier=user.user_id,
        display_name=user.name,
        metadata={
            "role": user.role.value,
            "document_scopes": sorted(user.document_scopes),
            "factory_access": sorted(user.factory_access),
        },
    )


def get_authenticated_user_context() -> UserContext:
    """Resolve the current Chainlit identity back to the trusted users.csv record."""
    authenticated_user = cl.user_session.get("user")
    if not isinstance(authenticated_user, cl.User):
        raise RuntimeError("No authenticated Chainlit user is available")

    user = users_by_id().get(authenticated_user.identifier)
    if user is None:
        raise RuntimeError("The authenticated user is no longer present in users.csv")
    return user
