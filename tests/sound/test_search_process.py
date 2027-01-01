from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.core import processes
from clipflow.core.files import file_lock
from clipflow.sound.search import search as sfx_search
from clipflow.sound.search.index import index_path, index_scope, open_index
from clipflow.sound.search.library import LocalSFX

BACKEND = SimpleNamespace(revision="model", dim=2)


@pytest.fixture
def library(workspace, monkeypatch):
    (workspace.root / "sounds").mkdir()
    (workspace.root / "sounds/one.wav").write_bytes(b"first")
    monkeypatch.setattr(sfx_search, "_STARTED", {})
    return LocalSFX(workspace, ["sounds"])


@pytest.fixture
def starts(monkeypatch):
    """Replace indexing processes with ones that already ended without a result."""
    started = []
    monkeypatch.setattr(sfx_search, "_start", lambda *args: started.append(args) or SimpleNamespace(poll=lambda: 0))
    return started


def finish(library, state="ready", error=None):
    with open_index(library.workspace) as db, db:
        db.execute("UPDATE scopes SET state=?,error=?", (state, error))


def test_a_running_process_is_not_doubled(library, starts, monkeypatch):
    monkeypatch.setattr(sfx_search, "_start", lambda *args: starts.append(args) or SimpleNamespace(poll=lambda: None))
    for _ in range(2):
        assert sfx_search.update_index(library, BACKEND)["state"] == "queued"
    assert len(starts) == 1
    sfx_search._STARTED.clear()  # Another session sees only the lock.
    scope, _ = index_scope(library, BACKEND)
    with file_lock(index_path(library.workspace), "sfx-" + scope):
        finish(library)
        (library.workspace.root / "sounds/two.wav").touch()
        report = sfx_search.update_index(library, BACKEND, refresh=True)
    assert report["state"] == "ready" and report["partial"] and len(starts) == 1


def test_the_process_runs_this_copy_of_clipflow_and_reports_a_crash(library, tmp_path, monkeypatch):
    copy = tmp_path / "copy"
    package = copy / "clipflow/sound/search"
    package.mkdir(parents=True)
    for folder in (package, *list(package.parents)[:2]):
        (folder / "__init__.py").touch()
    (package / "index.py").write_text("def main(root, scope):\n    raise SystemExit('copy crashed')\n")
    monkeypatch.setattr(processes, "__file__", str(copy / "clipflow/core/processes.py"))

    assert sfx_search.update_index(library, BACKEND)["state"] == "queued"
    process, = sfx_search._STARTED.values()
    process.wait(timeout=60)
    report = sfx_search.update_index(library, BACKEND)
    assert report["state"] == "failed" and "copy crashed" in report["error"]
    assert "refresh=true" in report["error"]
    assert sfx_search.index_status(library, BACKEND)["state"] == "failed"
    assert Path(process.args[0]).is_file()
