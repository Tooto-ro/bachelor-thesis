"""
tests/conftest.py
Shared pytest configuration and fixtures.

Adds the project root to sys.path so tests can import the implementation
modules (config, db, logger, etc.) regardless of where pytest is run from.
"""

import sys
from pathlib import Path

# add project root to path so `import config`, `import db` etc. work
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── tests that need a running Postgres ─────────────────────────────────────────
# Mark them with @pytest.mark.postgres (or pytestmark = pytest.mark.postgres for
# a whole file). They run when DB_BACKEND=postgres (the laptop) and are skipped
# everywhere else (VSC: DB_BACKEND=files), with the reason shown by `pytest -rs`.
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "postgres: needs a running Postgres (DB_BACKEND=postgres)")


def pytest_collection_modifyitems(config, items):
    import config as thesis_config            # the project's config.py
    if thesis_config.DB_BACKEND == "postgres":
        return
    skip = pytest.mark.skip(
        reason=f"needs Postgres (DB_BACKEND={thesis_config.DB_BACKEND})")
    for item in items:
        if "postgres" in item.keywords:
            item.add_marker(skip)