"""Use the primary test directory as the default pytest level."""

import os
from pathlib import Path

import pytest

_LEVELS = {"unit": "unit", "contracts": "contract", "integration": "integration", "e2e": "e2e"}


def pytest_configure(config):
    """Register marker descriptions for pytest --markers and strict mode."""
    # Entry points read the user's settings file; tests must never inherit it.
    os.environ["CLIPFLOW_SETTINGS"] = str(Path(__file__).parent / ".no-user-settings.json")
    for marker in (
        "unit: focused logic and numerical checks",
        "contract: interfaces, schemas, exports and architecture",
        "integration: interactions between components, storage and adapters",
        "e2e: complete workflows, process handoffs and reference renders",
        "core: daily unit, contract and selected integration checks",
    ):
        config.addinivalue_line("markers", marker)


def pytest_itemcollected(item):
    """Apply directory defaults before pytest evaluates marker expressions."""
    folder = item.path.relative_to(Path(__file__).parent).parts[0]
    explicit = [level for level in _LEVELS.values() if item.get_closest_marker(level) is not None]
    if len(explicit) > 1:
        raise pytest.UsageError(f"{item.nodeid} has conflicting test levels: {explicit}")
    level = explicit[0] if explicit else _LEVELS.get(folder, "integration")
    if not explicit:
        item.add_marker(level)
    if level in ("unit", "contract") and item.get_closest_marker("core") is None:
        item.add_marker("core")
