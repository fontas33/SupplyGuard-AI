"""Provision login passwords for users already present in users.csv."""

from __future__ import annotations

import argparse
from getpass import getpass

from app.ui.auth import PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH, set_user_password


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    set_password_parser = subparsers.add_parser(
        "set-password", help="set or reset a pre-provisioned user's password"
    )
    set_password_parser.add_argument("user_id", help="user_id from support-data/config/users.csv")
    args = parser.parse_args()

    password = getpass("New password: ")
    confirmation = getpass("Confirm password: ")
    if password != confirmation:
        parser.error("passwords do not match")
    if not PASSWORD_MIN_LENGTH <= len(password) <= PASSWORD_MAX_LENGTH:
        parser.error(
            f"password must be between {PASSWORD_MIN_LENGTH} and {PASSWORD_MAX_LENGTH} characters"
        )

    try:
        set_user_password(args.user_id, password)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Password set for {args.user_id}.")


if __name__ == "__main__":
    main()
