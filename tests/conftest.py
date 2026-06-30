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