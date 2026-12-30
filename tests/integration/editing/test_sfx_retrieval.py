"""Exercise durable progressive indexing without neural weights or production libraries."""

import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from clipflow.core.workspace import Workspace
from clipflow.sound.sfx import sound_search
from clipflow.sound.sfx import worker as monitor
from clipflow.sound.sfx.indexing import background as sfx_background
from clipflow.sound.sfx.indexing.background import BackgroundIndex
from clipflow.sound.sfx.indexing.clap_audio import Windows
from clipflow.sound.sfx.indexing.index_store import open_index
from clipflow.sound.sfx.indexing.retrieval import Snapshot, hybrid_top
from clipflow.sound.sfx.registry import LocalSFX
from clipflow.source.catalog.catalog_cache import catalog_lock


@pytest.fixture
def library(workspace):
    sounds = workspace.root / "sfxs"
    sounds.mkdir()
    (sounds / "b.wav").write_bytes(b"b")
    (sounds / "A.wav").write_bytes(b"a")
    return LocalSFX(workspace, ["sfxs"])


class Backend:
    revision = "model"
    dim = 2

    def __init__(self):
        self.calls = []
        self.before_second = None
        self.valid = True

    def current(self):
        return self.valid

    def audio(self, path, check):
        self.calls.append(path.name)
        if path.name == "b.wav" and self.before_second:
            self.before_second()
            check()
        if path.read_bytes() == b"bad":
            raise ValueError("bad recording")
        return feature([1, 0]), False

    def text(self, query):
        return np.array([1, 0], dtype=np.float32)


def feature(v):
    return Windows(np.array([v], dtype=np.float32), np.array([[0, 12, 6]]))


@pytest.fixture
def worker(library, monkeypatch):
    """Hold each monitor lock until teardown and advance its passes explicitly."""
    with ExitStack() as locks:
        def watch(ws, scope, mode):
            assert mode == "watch"
            process = locks.enter_context(ExitStack())
            process.enter_context(catalog_lock(ws.cache_path("clap", "index-v1"), "monitor-" + scope))
            return SimpleNamespace(poll=lambda: None, terminate=process.close)

        monkeypatch.setattr(monitor, "_spawn", watch)
        monkeypatch.setattr(monitor, "_MONITORS", {})
        yield BackgroundIndex(library.workspace)


def build(worker, library, backend, action="start"):
    """Run the requested pass with the test backend and publish its completion."""
    if action:
        worker.control(library, backend, action)
    ws = library.workspace
    scope, _ = sfx_background.index_scope(library, backend)
    with open_index(ws) as db:
        watch = monitor._Monitor(ws, scope, library, db)
        watch.beat(monotonic())
        _, watch.started = monitor._command(db, scope)
        with patch.object(sound_search, "ClapBackend", return_value=backend):
            monitor._pass(ws, scope, library, db)
        watch.child = SimpleNamespace(returncode=0)
        watch.finish_pass(monotonic(), monitor._command(db, scope)[0])
    return worker.control(library, backend, "status")


def test_refresh_and_deletion_of_selected_file(worker, library):
    backend = Backend()
    build(worker, library, backend)
    args = (library, backend, "air", 1)
    hit = worker.search(*args)["results"][0]
    assert (hit["provider"], hit["title"], hit["path"], hit["license"]) == ("local", "A", "sfxs/A.wav", None)
    (library.workspace.root / "sfxs/A.wav").unlink()
    report = worker.search(*args)
    assert report["partial"] and not report["results"]
    build(worker, library, backend, None)
    assert worker.search(*args)["results"][0]["path"] == "sfxs/b.wav"
    (library.workspace.root / "sfxs/c.wav").touch()
    assert build(worker, library, backend, "refresh")["catalog_total"] == 2
    assert backend.calls == ["A.wav", "b.wav", "c.wav"]


def test_live_search_uses_only_current_files_without_requesting_work(library, worker, monkeypatch):
    backend = Backend()
    ws = library.workspace
    monkeypatch.setattr(sound_search, "default_libraries", lambda _: [library])
    monkeypatch.setattr(sound_search, "ClapBackend", lambda _: backend)

    with patch.object(BackgroundIndex, "control", side_effect=AssertionError):
        assert sound_search.ready_sounds(ws, "air") == []
    build(worker, library, backend)
    expected = [row["path"] for row in worker.search(library, backend, "air", 10)["results"]]
    with patch.object(BackgroundIndex, "control", side_effect=AssertionError):
        assert sound_search.ready_sounds(ws, "air") == expected
        (ws.root / "sfxs/A.wav").unlink()
        assert sound_search.ready_sounds(ws, "air") == ["sfxs/b.wav"]
        (ws.root / "sfxs/b.wav").write_bytes(b"replaced")
        assert sound_search.ready_sounds(ws, "air") == []


def test_corrupt_vector_and_skipped_file_retry(library, worker):
    backend = Backend()
    (library.workspace.root / "sfxs/b.wav").write_bytes(b"bad")
    assert build(worker, library, backend)["skipped_count"] == 1
    backend.calls.clear()
    with open_index(library.workspace) as db:
        db.execute("UPDATE sfx_entries SET vector=? WHERE error IS NULL", (b"short",))
        db.commit()
    report = worker.search(library, backend, "air", 2)
    assert report["partial"] and not report["results"]
    assert build(worker, library, backend, None)["indexed"] == 1
    assert backend.calls == ["A.wav", "b.wav"]
    backend.calls.clear()
    report = worker.search(library, backend, "air", 2)
    assert report["skipped"] == [{"path": "sfxs/b.wav", "reason": "ValueError"}]
    assert not backend.calls
    (library.workspace.root / "sfxs/b.wav").write_bytes(b"fixed")
    assert build(worker, library, backend, "refresh")["skipped_count"] == 0
    assert backend.calls == ["b.wav"]


def test_failed_scan_and_mid_refresh_change_preserve_valid_files(library, worker, monkeypatch):
    backend = Backend()
    first = build(worker, library, backend)
    with monkeypatch.context() as patch:

        def fail(folder, *, onerror):
            onerror(PermissionError("denied"))

        patch.setattr(os, "walk", fail)
        failed = build(worker, library, backend, "refresh")
        assert failed["state"] == "failed"
        assert "PermissionError" in failed["error"] and failed["generation"] == first["generation"]
    (library.workspace.root / "sfxs/c.wav").touch()

    def change(path, check):
        path.write_bytes(b"changed")
        return feature([1, 0]), False

    monkeypatch.setattr(backend, "audio", change)
    assert "changed" in build(worker, library, backend, "refresh")["error"]
    report = worker.search(library, backend, "air", 5)
    assert report["matched"] == 2 and report["partial"]


def test_shared_vectors_follow_source_and_model_across_projects(library, worker, tmp_path, monkeypatch):
    import clipflow.core.workspace as workspace

    folder = tmp_path / "sfxs"
    monkeypatch.setattr(workspace, "asset_directory", lambda kind: folder)
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    backend = Backend()
    assert build(worker, LocalSFX(library.workspace, ["shared:sfx"]), backend)["indexed"] == 2
    other = tmp_path / "other"
    other.mkdir()
    local = LocalSFX(Workspace(other), ["shared:sfx"])
    second = BackgroundIndex(local.workspace)
    backend.calls.clear()
    (folder / "b.wav").write_bytes(b"changed")
    assert build(second, local, backend)["reused"] == 1
    assert backend.calls == ["b.wav"]
    # Neither a project folder nor a moved library recomputes the shared sounds.
    (other / "sfxs").mkdir()
    (other / "sfxs/own.wav").write_bytes(b"own")
    backend.calls.clear()
    both = LocalSFX(local.workspace, ["sfxs", "shared:sfx"])
    assert build(second, both, backend)["indexed"] == 3
    assert backend.calls == ["own.wav"]
    folder = folder.rename(tmp_path / "moved")
    backend.calls.clear()
    assert build(second, local, backend)["reused"] == 2 and not backend.calls
    backend.revision = "different"
    assert build(second, local, backend)["reused"] == 0


def test_repeated_decoder_failure_stops_and_refresh_recovers(worker, library, monkeypatch):
    backend = Backend()
    for i in range(12):
        (library.workspace.root / "sfxs" / f"z{i}.wav").touch()

    def broken(path, check):
        if path.name == "A.wav":
            return feature([1, 0]), False
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr=b"decoder error")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "audio", broken)
        status = build(worker, library, backend)
        assert status["state"] == "failed"
        assert status["partial"] and status["indexed"] == 1
        assert status["processed"] < status["catalog_total"]
        assert "CalledProcessError" in status["error"]
        with open_index(library.workspace) as db, db:
            db.execute("UPDATE sfx_progress SET state='ready', error=NULL")
        assert worker.control(library, backend, "status")["state"] == "failed"
    repaired = build(worker, library, backend, "refresh")
    assert repaired["indexed"] == 14 and repaired["reused"] == 1 and not repaired["partial"]


def test_top_ten_title_tiebreak_and_limit():
    titles = ["click", "camera B", "camera A", "camera camera"] + [str(i) for i in range(6)]
    paths = tuple(t + ".wav" for t in titles + ["camera shutter"])
    snapshot = Snapshot(paths, ("s",) * 11, np.ones((11, 1)), (), (1, 0))
    ranked = hybrid_top(snapshot, np.array([1]), "a camera shutter", 10)
    assert [row["title"] for row, _ in ranked[:3]] == titles[1:4]
    assert all(row["title_hits"] <= 1 for row, _ in ranked)
    assert hybrid_top(snapshot, np.array([1]), "a camera shutter", 1) == ranked[:1]


def test_complete_inventory_past_10000(library, worker, monkeypatch):
    paths = [f"sfxs/{i:05}.wav" for i in range(10230)] + ["sfxs/target.wav"]
    monkeypatch.setattr(library, "paths", lambda *, check: paths)
    monkeypatch.setattr(library.workspace, "sound_effect", Path)
    monkeypatch.setattr(sfx_background, "source_signature", str)
    backend = Backend()

    def encode(path, check):
        return feature([1, 0] if path.name == "target.wav" else [0, 1]), False

    monkeypatch.setattr(backend, "audio", encode)
    build(worker, library, backend)
    report = worker.search(library, backend, "target", 1)
    assert report["matched"] == report["catalog_total"] == 10231
    assert report["results"][0]["path"] == paths[-1]
    assert report["cache_hits"] == 10231


def test_warm_defaults_and_search_after_stop(worker, library, monkeypatch):
    from clipflow.sound.sfx import sound_cues

    ws = library.workspace
    backend = Backend()
    monkeypatch.setattr(sound_search, "ClapBackend", lambda ws: backend)
    monkeypatch.setattr(sound_cues, "default_libraries", lambda ws: [library])
    sound_cues.warm_sfx(ws)
    assert worker.control(library, backend, "status")["state"] == "queued"
    assert build(worker, library, backend, None)["indexed"] == 2
    worker.control(library, backend, "stop")
    scope, _ = sfx_background.index_scope(library, backend)
    monitor._MONITORS.pop((ws.root, scope)).terminate()
    (ws.root / "sfxs/c.wav").write_bytes(b"c")
    sound_cues.warm_sfx(ws)
    assert worker.control(library, backend, "status")["state"] == "stopped"
    first = sound_cues.rank_sfx(ws, "tap", None)
    assert first["partial"] and first["matched"] == 2 and first["state"] == "queued"
    assert build(worker, library, backend, None)["reused"] == 2
    final = sound_cues.rank_sfx(ws, "tap", None)
    assert not final["partial"] and final["matched"] == 3
    assert backend.calls == ["A.wav", "b.wav", "c.wav"]


def test_many_readers_share_only_completed_files(worker, library):
    from concurrent.futures import ThreadPoolExecutor

    backend = Backend()
    args = (library, backend, "tap", 3)
    assert worker.search(*args)["partial"]

    def inspect():
        other = BackgroundIndex(library.workspace)
        with ThreadPoolExecutor(max_workers=5) as pool:
            reports = list(pool.map(lambda _: other.search(*args), range(25)))
        assert all(r["indexed"] == r["indexed_windows"] == 1 and r["partial"] for r in reports)
        assert all(r["progress_bar"] == "[##########----------] 1/2" for r in reports)
        assert all(r["results"][0]["path"] == "sfxs/A.wav" for r in reports)
        assert other.control(library, backend, "status")["writer_active"]

    backend.before_second = inspect
    assert build(worker, library, backend, None)["progress_percent"] == 100
    assert backend.calls == ["A.wav", "b.wav"]
    assert not worker.search(*args)["partial"]


def test_pause_resume_and_reuse(worker, library):
    backend = Backend()

    def pause():
        assert worker.control(library, backend, "pause")["state"] == "pausing"

    backend.before_second = pause
    status = build(worker, library, backend)
    assert status["state"] == "paused" and status["indexed"] == 1
    assert worker.search(library, backend, "click", 3)["state"] == "paused"
    worker.resume(lambda _: pytest.fail("manual pause must be respected"))
    backend.before_second = None
    assert build(worker, library, backend, "resume")["reused"] == 1
    assert backend.calls.count("A.wav") == 1


def test_model_changes_mid_job(worker, library):
    backend = Backend()
    backend.valid = False
    assert "CLAP model changed" in build(worker, library, backend)["error"]


def test_resume_only_original_binding_after_interruption(worker, library):
    backend = Backend()
    worker.control(library, backend, "start")
    scope, _ = sfx_background.index_scope(library, backend)
    monitor._MONITORS.pop((library.workspace.root, scope)).terminate()
    assert worker.control(library, backend, "status")["state"] == "interrupted"
    newer = Backend()
    newer.revision = "new"
    fresh = BackgroundIndex(library.workspace)
    fresh.resume(lambda folders: (library, newer))
    assert fresh.control(library, newer, "status")["state"] == "idle"
    with open_index(library.workspace) as db:
        assert monitor._command(db, scope) == ("running", 1)
        fresh.resume(lambda folders: (LocalSFX(library.workspace, folders), backend))
        assert monitor._command(db, scope) == ("running", 2)
    assert build(fresh, library, backend, None)["indexed"] == 2


def test_skips_never_count_as_searchable(worker, library):
    for path in (library.workspace.root / "sfxs").glob("*.wav"):
        path.write_bytes(b"bad")
    backend = Backend()
    status = build(worker, library, backend)
    assert status["processed"] == status["skipped_count"] == 2
    assert not status["search_available"] and not status["indexed_windows"]
    assert worker.search(library, backend, "air", 1)["results"] == []


@pytest.mark.parametrize("payload", [b"null", b'{"projection_dim": 0}'])
def test_incomplete_model_diagnostic(library, monkeypatch, payload):
    from clipflow.sound.sfx.sound_search import ClapBackend

    model = library.workspace.root / "model"
    model.mkdir()
    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(model))
    (model / "weights.bin").touch()
    (model / "config.json").write_bytes(payload)
    with pytest.raises(ValueError, match="CLAP"):
        ClapBackend(library.workspace)
