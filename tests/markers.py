"""pytest markers shared by the tests (test-only: imports pytest).

Kept out of app/fakes.py on purpose: the UI loads FakeBridge in Docker without the dev
packages, so fakes.py must import without pytest. Not in conftest.py: tests never import it.
"""

from __future__ import annotations

import pytest

from app.fakes import DATA_HINT, SUPPORT_DATA

# Tests that need support-data/ use `pytestmark = needs_support_data`: skip with a hint, no fail.
needs_support_data = pytest.mark.skipif(not SUPPORT_DATA.is_dir(), reason=DATA_HINT)
