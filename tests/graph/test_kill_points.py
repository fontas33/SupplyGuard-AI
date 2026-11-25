"""app/graph/kill_points.py: inside_execute tells the script the stored write before the kill
(#27, Antonia), and nobody else: the eval passes no on_write, so nothing is printed."""

from __future__ import annotations

from datetime import date
from typing import NoReturn

import pytest
from markers import needs_support_data

from app.adapters.tools import fake_tools
from app.contracts import CreatePO
from app.fakes import FakeProcurement
from app.graph.kill_points import with_kill
from graph.test_rerun_investigate import Killed

pytestmark = needs_support_data

ACTION = CreatePO(
    supplier_id="S004",
    component_id="MC-17",
    qty=3000,
    unit_price_eur=7.2,
    requested_delivery_date=date(2026, 12, 1),
)


def die() -> NoReturn:
    raise Killed("kill -9 (test)")


def write(on_write: list[str] | None) -> None:
    tools = fake_tools()
    procurement = tools.procurement
    assert isinstance(procurement, FakeProcurement)
    killing = with_kill(
        tools, "inside_execute", die, on_write=None if on_write is None else on_write.append
    )
    with pytest.raises(Killed):
        killing.procurement.execute(
            ACTION, approval_id="h", idempotency_key="C-1:h:0", approved_by=["u-pm-01"]
        )
    assert list(procurement.executed) == ["C-1:h:0"]  # stored, then the kill


def test_inside_execute_tells_the_stored_key_before_the_kill() -> None:
    seen: list[str] = []
    write(seen)
    assert seen == ["C-1:h:0"]


def test_without_on_write_nothing_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    write(None)  # as the eval adapter calls with_kill
    assert "wrote" not in capsys.readouterr().out
