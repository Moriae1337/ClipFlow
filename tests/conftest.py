"""Isolate every test from the user's own settings, data and Live window."""

import os
from pathlib import Path

import pytest


def pytest_configure():
    """Keep every test away from the user's settings and data."""
    # Entry points read the user's settings file; tests must never inherit it.
    os.environ["CLIPFLOW_SETTINGS"] = str(Path(__file__).parent / ".no-user-settings.json")
    # Keep Live manual unless the test explicitly exercises offers or automatic launch.
    os.environ["CLIPFLOW_OPEN_LIVE"] = "0"
    os.environ["CLIPFLOW_SKILLS"] = "0"
    # A data folder set for the whole system would receive every test's catalog, cache and saved effects.
    for key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR"):
        os.environ.pop(key, None)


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


@pytest.fixture
def plain_replies(monkeypatch):
    """Leave session guidance out of replies that a test compares exactly."""
    from clipflow.agent.mcp.advice import Advice

    monkeypatch.setattr(Advice, "attach", lambda self, connection, route, arguments, result, *_: result)


@pytest.fixture
def editor(tmp_path, plain_replies):
    """Create an MCP server with plain replies in this test's workspace."""
    from tests.helpers.compact import client

    return client(tmp_path)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Keep sound scans and caches inside the test workspace."""
    from clipflow.core.workspace import Workspace

    for key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)
    return Workspace(tmp_path)
