"""Shared workspaces for local indexing tests."""

import pytest

from clipflow.core.workspace import Workspace


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Keep SFX scans and caches inside the test workspace."""
    for key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)
    return Workspace(tmp_path)
