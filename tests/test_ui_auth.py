"""Authentication behavior for the Chainlit interface."""

from argon2 import PasswordHasher

from app.ui.auth import users_by_id, users_by_login_name, verify_credentials


def test_login_requires_an_existing_user_and_matching_password() -> None:
    users = users_by_id()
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
