"""Use the primary test directory as the default pytest level."""

import os
from pathlib import Path

import pytest

_LEVELS = {"unit": "unit", "contracts": "contract", "integration": "integration", "e2e": "e2e"}


def pytest_configure(config):
    """Register marker descriptions for pytest --markers and strict mode."""
    # Entry points read the user's settings file; tests must never inherit it.
    os.environ["CLIPFLOW_SETTINGS"] = str(Path(__file__).parent / ".no-user-settings.json")
    # Keep Live manual unless the test explicitly exercises offers or automatic launch.
    os.environ["CLIPFLOW_OPEN_LIVE"] = "0"
    os.environ["CLIPFLOW_SKILLS"] = "0"
    # A data folder set for the whole system would receive every test's catalog, cache and saved effects.
    for key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR"):
        os.environ.pop(key, None)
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


@pytest.fixture(autouse=True)
def _restore_applied_settings():
    """Undo settings a test's `settings.save` filled into this process, so they never leak into later tests."""
    from clipflow.setup import settings

    before, applied = dict(os.environ), set(settings._applied)
    yield
    for key in settings._applied - applied:
        if key in before:
            os.environ[key] = before[key]
        else:
            os.environ.pop(key, None)
    settings._applied.clear()
    settings._applied.update(applied)


@pytest.fixture
def choose_project_folder(tmp_path_factory, monkeypatch):
    """Return a function that sets the project folder as the player's Settings do, or clears it with `None`."""
    from clipflow.core import project_folder
    from clipflow.setup import settings

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path_factory.mktemp("settings") / "settings.json"))

    def choose(folder):
        settings.save(settings.PROJECT_DIR, str(folder or ""))
        chosen = project_folder.current()
        return chosen and chosen[0]

    return choose
