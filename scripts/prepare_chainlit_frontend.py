"""Prepare Chainlit's frontend build with the SupplyGuard logos."""

from __future__ import annotations

import shutil
from pathlib import Path

import chainlit

ROOT = Path(__file__).resolve().parents[1]
CHAINLIT_BUILD = Path(chainlit.__file__).resolve().parent / "frontend" / "dist"
CUSTOM_BUILD = ROOT / "public" / "build"


def prepare_frontend() -> None:
    if not CHAINLIT_BUILD.is_dir():
        raise FileNotFoundError(f"Chainlit frontend build not found: {CHAINLIT_BUILD}")

    CUSTOM_BUILD.mkdir(parents=True, exist_ok=True)
    shutil.copytree(CHAINLIT_BUILD, CUSTOM_BUILD, dirs_exist_ok=True)

    for theme in ("light", "dark"):
        logo = ROOT / "public" / f"logo_{theme}.svg"
        shutil.copy2(logo, CUSTOM_BUILD / logo.name)


if __name__ == "__main__":
    prepare_frontend()
