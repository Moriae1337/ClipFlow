"""Test durable control and filesystem changes without model downloads."""

import os
from contextlib import nullcontext
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from clipflow.sound.sfx import worker as sfx_worker
from clipflow.sound.sfx.indexing import folder_watch
from clipflow.sound.sfx.indexing.background import _status
from clipflow.sound.sfx.indexing.index_store import open_index
from clipflow.sound.sfx.registry import LocalSFX
from clipflow.source.catalog.catalog_cache import catalog_lock


@pytest.fixture
def control(workspace):
    def run(action):
        return sfx_worker.control(workspace, "abc", ["sounds"], action, _status)

    return run


def test_restart_pause_stop(control, monkeypatch):
    starts = []
    monkeypatch.setattr(sfx_worker, "_spawn", lambda *args: starts.append(args))

    assert control("status")["state"] == "idle"
    assert control("start")["state"] == "queued"
    assert control("status")["state"] == "interrupted"
    control("search")
    assert len(starts) == 2
    assert control("pause")["state"] == "paused"
    for action in ("search", "status", "refresh"):
        assert control(action)["state"] == "paused"
    assert len(starts) == 2
    assert control("resume")["state"] == "queued"
    assert control("stop")["state"] == "stopped"
    assert control("warm")["state"] == "stopped"
    assert control("search")["state"] == "queued"
    assert len(starts) == 4


def test_search_reuses_monitor_before_its_first_heartbeat(control, monkeypatch):
    starts = []
    monitor = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(sfx_worker, "_MONITORS", {})
    monkeypatch.setattr(sfx_worker, "_spawn", lambda *args: starts.append(args) or monitor)
    for action in ("search", "status", "search"):
        report = control(action)
        assert report["state"] == "queued"
    assert len(starts) == 1


def test_orphan_writer_is_not_replaced(workspace, control, monkeypatch):
    monkeypatch.setattr(sfx_worker, "_spawn", lambda *args: pytest.fail("duplicate worker"))
    with open_index(workspace) as db, db:
        db.execute("INSERT INTO sfx_progress VALUES('abc','[]','indexing',3,2,0,5,0,NULL)")
    with catalog_lock(workspace.cache_path("clap", "index-v1"), "sfx-abc"):
        for action in ("start", "pause"):
            with pytest.raises(RuntimeError, match="writer lock"):
                control(action)


@pytest.mark.parametrize("state, desired, action, target", [
    ("idle", None, "pause", None),
    ("ready", "paused", "search", None),
    ("ready", "stopped", "refresh", "running"),
    ("failed", "running", "search", None),
    ("failed", "running", "resume", "running"),
    ("ready", "running", "search", None),
    ("ready", "running", "refresh", "running"),
    ("indexing", "running", "pause", "paused"),
    ("indexing", "running", "stop", "stopped"),
])
def test_worker_target(state, desired, action, target):
    active = desired == "running"
    worker = sfx_worker._WorkerState(state, desired, held=active, alive=active, writer=active)
    assert worker.target(action) == target


def test_only_changed_files_need_writer_checks(monkeypatch):
    checked = []
    monkeypatch.setattr(folder_watch, "writable_by_others", lambda path: checked.append(path) or path == "new")
    previous = {"same": (1, 1), "changed": (1, 2), "gone": (1, 3)}
    current = {"same": (1, 1), "changed": (1, 3), "new": (1, 4)}
    assert folder_watch.has_open_writers(current, previous)
    assert checked == ["changed", "new"]


def test_inventory_only_audio(tmp_path):
    path = tmp_path / "one.wav"
    folders = [tmp_path]
    path.write_bytes(b"first")
    first = folder_watch.inventory(folders)
    (tmp_path / "CREDITS.csv").write_text("path,title")
    assert first == folder_watch.inventory(folders)
    path.write_bytes(b"second")
    assert first != folder_watch.inventory(folders)
    path.rename(tmp_path / "two.wav")
    assert str(path) not in folder_watch.inventory(folders)


def test_retries_a_crashed_pass_and_keeps_checkpoints(workspace, monkeypatch):
    from itertools import count

    clock = count()
    monkeypatch.setattr(sfx_worker, "monotonic", lambda: next(clock))
    monkeypatch.setattr(folder_watch, "notifications", lambda folders: nullcontext(lambda: False))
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
    with folder_watch.notifications([tmp_path]) as changed:
        with path.open("wb") as stream:
            stream.write(b"partial")
            stream.flush()
            event()
            assert folder_watch.writable_by_others(str(path))
        assert not folder_watch.writable_by_others(str(path))
        path.write_bytes(b"replacement")
        event()
        renamed = path.rename(tmp_path / "2.wav")
        event()
        renamed.unlink()
        event()


def test_worker_runs_the_same_copy_of_clipflow_and_reports_a_crash(workspace, control, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    copy = tmp_path / "copy"
    package = copy / "clipflow/sound/sfx"
    package.mkdir(parents=True)
    for folder in (copy / "clipflow", copy / "clipflow/sound", package):
        (folder / "__init__.py").touch()
    (package / "worker.py").write_text("def main(root, scope, mode):\n    raise SystemExit('copy ' + mode)\n")
    monkeypatch.setattr(sfx_worker.processes, "__file__", str(copy / "clipflow/core/processes.py"))

    assert control("start")["state"] == "queued"
    sfx_worker._MONITORS[workspace.root, "abc"].wait(timeout=60)
    report = control("search")
    assert report["state"] == "failed" and "copy watch" in report["error"]
    assert "refresh=true" in report["error"]
    assert control("status")["state"] == "failed"
    shutil.rmtree(copy)
    assert Path(sfx_worker._MONITORS.pop((workspace.root, "abc")).args[0]).is_file()
