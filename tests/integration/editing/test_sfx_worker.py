"""Test durable control and filesystem changes without model downloads."""

import os
from contextlib import nullcontext
from time import monotonic, sleep

import pytest

from clipflow.core.workspace import Workspace
from clipflow.sound.sfx import worker as sfx_worker
from clipflow.sound.sfx.indexing.background import _status
from clipflow.sound.sfx.indexing.index_store import open_index
from clipflow.sound.sfx.registry import LocalSFX
from clipflow.sound.sfx.worker import inventory, notifications, writable_by_others
from clipflow.source.catalog.catalog_cache import catalog_lock


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)
    return Workspace(tmp_path)


def test_restart_pause_stop(workspace, monkeypatch):
    starts = []
    monkeypatch.setattr(sfx_worker, "_spawn", lambda *args: starts.append(args))

    def request(action):
        return sfx_worker.control(workspace, "abc", ["sounds"], action, _status)

    assert request("status")["state"] == "idle"
    assert request("start")["state"] == "queued"
    assert request("status")["state"] == "interrupted"
    request("search")
    assert len(starts) == 2
    assert request("pause")["state"] == "paused"
    for action in ("search", "status", "refresh"):
        assert request(action)["state"] == "paused"
    assert len(starts) == 2
    assert request("resume")["state"] == "queued"
    assert request("stop")["state"] == "stopped"
    assert request("search")["state"] == "stopped"
    assert len(starts) == 3


def test_search_reuses_monitor_before_its_first_heartbeat(workspace, monkeypatch):
    from types import SimpleNamespace

    starts = []
    monitor = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(sfx_worker, "_MONITORS", {})
    monkeypatch.setattr(sfx_worker, "_spawn", lambda *args: starts.append(args) or monitor)
    for action in ("search", "status", "search"):
        report = sfx_worker.control(workspace, "abc", ["sounds"], action, _status)
        assert report["state"] == "queued"
    assert len(starts) == 1


def test_legacy_writer_is_not_replaced(workspace, monkeypatch):
    monkeypatch.setattr(sfx_worker, "_spawn", lambda *args: pytest.fail("duplicate worker"))
    with open_index(workspace) as db, db:
        db.execute("INSERT INTO sfx_progress VALUES('abc','[]','indexing',3,2,0,5,0,NULL)")
    with catalog_lock(workspace.cache_path("clap", "index-v1"), "sfx-abc"):
        result = sfx_worker.control(workspace, "abc", ["sounds"], "start", _status)
        assert result["writer_active"] and result["external_worker"]
        with pytest.raises(RuntimeError, match="legacy"):
            sfx_worker.control(workspace, "abc", ["sounds"], "pause", _status)


def test_inventory_only_audio(tmp_path):
    path = tmp_path / "one.wav"
    folders = [tmp_path]
    path.write_bytes(b"first")
    first = inventory(folders)
    (tmp_path / "CREDITS.csv").write_text("path,title")
    assert first == inventory(folders)
    path.write_bytes(b"second")
    assert first != inventory(folders)
    path.rename(tmp_path / "two.wav")
    assert str(path) not in inventory(folders)


def test_retries_a_crashed_pass_and_keeps_checkpoints(workspace, monkeypatch):
    from itertools import count
    from types import SimpleNamespace

    clock = count()
    monkeypatch.setattr(sfx_worker, "monotonic", lambda: next(clock))
    monkeypatch.setattr(sfx_worker, "notifications", lambda folders: nullcontext(lambda: False))
    folder = workspace.root / "sounds"
    folder.mkdir()
    starts = []
    with open_index(workspace) as db:
        with db:
            db.execute("INSERT INTO sfx_progress VALUES('abc','[]','indexing',3,2,0,5,0,NULL)")
            db.execute("INSERT INTO sfx_workers(scope,desired) VALUES('abc','running')")

        def launch(*args):
            starts.append(args)
            assert db.execute("SELECT indexed FROM sfx_progress").fetchone() == (2,)
            code = 1 if len(starts) == 1 else 0
            if code == 0:
                with db:
                    db.execute("UPDATE sfx_progress SET state='ready',indexed=3")
            return SimpleNamespace(pid=123, returncode=code, poll=lambda: code)

        def step(_):
            assert next(clock) < 50
            if db.execute("SELECT completed FROM sfx_workers").fetchone() == (1,):
                with db:
                    db.execute("UPDATE sfx_workers SET desired='stopped'")

        monkeypatch.setattr(sfx_worker, "_spawn", launch)
        monkeypatch.setattr(sfx_worker, "sleep", step)
        sfx_worker._Monitor(workspace, "abc", LocalSFX(workspace, ["sounds"]), db).run()
        assert len(starts) == 2
        assert db.execute("SELECT indexed,state FROM sfx_progress").fetchone() == (3, "stopped")


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing and notification API")
def test_open_copy_and_windows_events(tmp_path):
    def event():
        deadline = monotonic() + 3
        while not changed():
            assert monotonic() < deadline
            sleep(0.02)

    path = tmp_path / "1.wav"
    with notifications([tmp_path]) as changed:
        with path.open("wb") as stream:
            stream.write(b"partial")
            stream.flush()
            event()
            assert writable_by_others(str(path))
        assert not writable_by_others(str(path))
        path.write_bytes(b"replacement")
        event()
        renamed = path.rename(tmp_path / "2.wav")
        event()
        renamed.unlink()
        event()


def test_worker_runs_the_same_copy_of_clipflow_and_reports_a_crash(workspace, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    copy = tmp_path / "copy"
    package = copy / "clipflow/sound/sfx"
    package.mkdir(parents=True)
    for folder in (copy / "clipflow", copy / "clipflow/sound", package):
        (folder / "__init__.py").touch()
    (package / "worker.py").write_text("def main(root, scope, mode):\n    raise SystemExit('copy ' + mode)\n")
    monkeypatch.setattr(sfx_worker.processes, "__file__", str(copy / "clipflow/core/processes.py"))

    def request(action):
        return sfx_worker.control(workspace, "abc", ["sounds"], action, _status)

    assert request("start")["state"] == "queued"
    sfx_worker._MONITORS[workspace.root, "abc"].wait(timeout=60)
    report = request("search")
    assert report["state"] == "failed" and "copy watch" in report["error"]
    assert request("status")["state"] == "failed"
    shutil.rmtree(copy)
    assert Path(sfx_worker._MONITORS.pop((workspace.root, "abc")).args[0]).is_file()
