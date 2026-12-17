"""Exercise durable progressive indexing without neural weights or production libraries."""

import os
import subprocess
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

from clipflow.application.editing import sfx_background
from clipflow.application.editing.sfx_background import BackgroundIndex
from clipflow.application.editing.sfx_index_store import open_index
from clipflow.application.editing.sfx_retrieval import Snapshot, hybrid_top
from clipflow.application.editing.sfx_windows import Windows
from clipflow.application.mcp.local_sfx import LocalSFX
from clipflow.application.mcp.workspace import Workspace


@pytest.fixture
def library(tmp_path, monkeypatch):
    for key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_CACHE_DIR", "CLIPFLOW_SFX_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    sounds = tmp_path / "sfxs"
    sounds.mkdir()
    (sounds / "b.wav").write_bytes(b"b")
    (sounds / "A.wav").write_bytes(b"a")
    return LocalSFX(Workspace(tmp_path), ["sfxs"])


class Backend:
    revision = "model"
    dim = 2

    def __init__(self):
        self.calls = []
        self.block = None
        self.entered = Event()
        self.release = Event()
        self.valid = True

    def current(self):
        return self.valid

    def audio(self, path, check):
        self.calls.append(path.name)
        if path.name == self.block:
            self.entered.set()
            while not self.release.wait(0.01):
                check()
        if path.read_bytes() == b"bad":
            raise ValueError("bad recording")
        return feature([1, 0]), False

    def text(self, query):
        return np.array([1, 0], dtype=np.float32)


def feature(v):
    return Windows(np.array([v], dtype=np.float32), np.array([[0, 12, 6]]))


@pytest.fixture
def worker(library):
    index = BackgroundIndex(library.workspace)
    try:
        yield index
    finally:
        index.close()


def wait(worker, library, backend, state="ready", timeout=15):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        status = worker.control(library, backend, "status")
        if status["state"] == state:
            return status
        assert status["state"] != "failed", status
        sleep(0.01)
    pytest.fail(str(status))


def build(worker, library, backend, action="start"):
    worker.control(library, backend, action)
    return wait(worker, library, backend)


def test_disk_memory_and_changes(worker, library, monkeypatch):
    backend = Backend()
    initial = build(worker, library, backend)
    assert initial["reused"] == 0 and backend.calls == ["A.wav", "b.wav"]
    backend.calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(library, "candidates", lambda: pytest.fail("unexpected scan"))
        assert worker.search(library, backend, "air", 1)["index_status"] == "disk"
        assert worker.search(library, backend, "air", 1)["index_status"] == "memory"
        other = BackgroundIndex(library.workspace)
        try:
            assert other.search(library, backend, "air", 1)["index_status"] == "disk"
        finally:
            other.close()
    folder = library.workspace.root / "sfxs"
    (folder / "b.wav").write_bytes(b"changed")
    (folder / "new.wav").write_bytes(b"new")
    updated = build(worker, library, backend, "refresh")
    assert updated["reused"] == 1 and backend.calls == ["new.wav", "b.wav"]
    assert updated["generation"] > initial["generation"]
    assert worker.search(library, backend, "air", 1)["cache_hits"] == 3
    backend.calls.clear()
    (folder / "A.wav").unlink()
    status = build(worker, library, backend, "refresh")
    assert status["reused"] == 2 and not backend.calls
    assert [r["path"] for r in worker.search(library, backend, "air", 5)["results"]] == [
        "sfxs/b.wav",
        "sfxs/new.wav",
    ]
    backend.revision = "other"
    assert build(worker, library, backend)["reused"] == 0
    assert backend.calls == ["b.wav", "new.wav"]


def test_expiry_and_deletion_of_selected_file(worker, library, monkeypatch):
    backend = Backend()
    build(worker, library, backend)
    args = (library, backend, "air", 1)
    assert worker.search(*args)["results"][0]["path"] == "sfxs/A.wav"
    (library.workspace.root / "sfxs/A.wav").unlink()
    report = worker.search(*args)
    assert report["partial"] and not report["results"]
    wait(worker, library, backend)
    assert worker.search(*args)["results"][0]["path"] == "sfxs/b.wav"
    (library.workspace.root / "sfxs/c.wav").touch()
    monkeypatch.setattr(sfx_background, "MAX_AGE_SECONDS", 0)
    worker.search(*args)
    assert wait(worker, library, backend)["catalog_total"] == 2
    assert backend.calls == ["A.wav", "b.wav", "c.wav"]


def test_credits_refresh_does_not_touch_audio(worker, library):
    backend = Backend()
    initial = build(worker, library, backend)
    sheet = library.workspace.root / "sfxs/CREDITS.csv"
    sheet.write_text("path,tags,sound_id\nA.wav,rain,1\n")
    backend.calls.clear()
    first = worker.search(library, backend, "storm", 5, tags=["rain"])
    assert first["results"][0]["sound_id"] == "1"
    sheet.write_text("path,tags,sound_id\nb.wav,wind,22\n")
    assert not worker.search(library, backend, "storm", 5, tags=["rain"])["results"]
    updated = worker.search(library, backend, "storm", 5, tags=["wind"])
    assert updated["results"][0]["sound_id"] == "22"
    assert updated["generation"] == initial["generation"] and not backend.calls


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
    assert wait(worker, library, backend)["indexed"] == 1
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
        worker.control(library, backend, "refresh")
        failed = wait(worker, library, backend, "failed")
        assert "PermissionError" in failed["error"] and failed["generation"] == first["generation"]
    (library.workspace.root / "sfxs/c.wav").touch()

    def change(path, check):
        path.write_bytes(b"changed")
        return feature([1, 0]), False

    monkeypatch.setattr(backend, "audio", change)
    worker.control(library, backend, "refresh")
    assert "changed" in wait(worker, library, backend, "failed")["error"]
    report = worker.search(library, backend, "air", 5)
    assert report["matched"] == 2 and report["partial"]


def test_shared_binding_change(library, worker, tmp_path, monkeypatch):
    import clipflow.application.mcp.workspace as workspace

    local = LocalSFX(library.workspace, ["shared:sfx"])
    backend = Backend()
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / (name + ".wav")).touch()
        monkeypatch.setattr(workspace, "asset_directory", lambda kind, selected=folder: selected)
        build(worker, local, backend)
        assert worker.search(local, backend, "tap", 1)["results"][0]["path"] == "shared:sfx/" + name + ".wav"


def test_shared_vectors_follow_source_and_model_across_projects(library, worker, tmp_path, monkeypatch):
    import clipflow.application.mcp.workspace as workspace

    folder = tmp_path / "sfxs"
    monkeypatch.setattr(workspace, "asset_directory", lambda kind: folder)
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    backend = Backend()
    assert build(worker, LocalSFX(library.workspace, ["shared:sfx"]), backend)["indexed"] == 2
    other = tmp_path / "other"
    other.mkdir()
    local = LocalSFX(Workspace(other), ["shared:sfx"])
    second = BackgroundIndex(local.workspace)
    try:
        backend.calls.clear()
        (folder / "b.wav").write_bytes(b"changed")
        assert build(second, local, backend)["reused"] == 1
        assert backend.calls == ["b.wav"]
        backend.revision = "different"
        assert build(second, local, backend)["reused"] == 0
    finally:
        second.close()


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
        worker.control(library, backend, "start")
        status = wait(worker, library, backend, "failed")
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
    monkeypatch.setattr(library, "_matching_paths", lambda query, check: paths)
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


def test_search_before_first_file_and_while_second_is_blocked(worker, library):
    backend = Backend()
    backend.block = "b.wav"
    args = (library, backend, "click", 3)
    first = worker.search(*args)
    assert first["partial"]
    assert backend.entered.wait(5)
    partial = worker.search(*args)
    assert partial["partial"] and partial["indexed"] == 1 and partial["progress_percent"] == 50
    assert partial["results"][0]["path"] == "sfxs/A.wav"
    assert worker.control(library, backend, "refresh")["state"] == "indexing"
    backend.release.set()
    assert wait(worker, library, backend)["indexed"] == 2
    assert not worker.search(*args)["partial"]
    assert backend.calls == ["A.wav", "b.wav"]


def test_pause_resume_and_reuse(worker, library):
    backend = Backend()
    backend.block = "b.wav"
    worker.control(library, backend, "start")
    assert backend.entered.wait(5)
    assert worker.control(library, backend, "pause")["state"] == "pausing"
    assert wait(worker, library, backend, "paused")["indexed"] == 1
    assert worker.search(library, backend, "click", 3)["state"] == "paused"
    worker.resume(lambda _: pytest.fail("manual pause must be respected"))
    backend.release.set()
    assert build(worker, library, backend, "resume")["reused"] == 1
    assert backend.calls.count("A.wav") == 1


def test_resume_after_shutdown_and_single_writer(worker, library):
    backend = Backend()
    backend.block = "b.wav"
    worker.control(library, backend, "start")
    assert backend.entered.wait(5)
    other = BackgroundIndex(library.workspace)
    try:
        assert other.control(library, backend, "start")["external_worker"]
        assert other.search(library, backend, "tap", 1)["indexed"] == 1
        worker.close()
        with pytest.raises(RuntimeError, match="closing"):
            worker.control(library, backend, "start")
        assert other.control(library, backend, "status")["state"] == "interrupted"
        backend.release.set()
        other.resume(lambda folders: (LocalSFX(library.workspace, folders), backend))
        assert wait(other, library, backend)["reused"] == 1
        assert backend.calls.count("A.wav") == 1
    finally:
        other.close()


def test_empty_library(worker, library):
    folder = library.workspace.root / "empty"
    folder.mkdir()
    local = LocalSFX(library.workspace, ["empty"])
    backend = Backend()
    status = build(worker, local, backend)
    assert status["progress_percent"] == 100 and not status["search_available"]
    assert worker.search(local, backend, "wind", 1)["results"] == []


def test_model_changes_mid_job(worker, library):
    backend = Backend()
    backend.valid = False
    worker.control(library, backend, "start")
    assert "CLAP model changed" in wait(worker, library, backend, "failed")["error"]


def test_pause_before_first_publish(worker, library):
    backend = Backend()
    backend.block = "A.wav"
    worker.control(library, backend, "start")
    assert backend.entered.wait(5)
    assert worker.search(library, backend, "air", 3)["results"] == []
    worker.control(library, backend, "pause")
    assert wait(worker, library, backend, "paused")["processed"] == 0


def test_queue_pause_does_not_wait_for_other_library(worker, library):
    first = Backend()
    first.block = "A.wav"
    worker.control(library, first, "start")
    assert first.entered.wait(5)
    second = Backend()
    second.revision = "other"
    assert worker.control(library, second, "start")["state"] == "queued"
    assert worker.control(library, second, "pause")["state"] == "paused"
    first.release.set()
    wait(worker, library, first)
    assert not second.calls
    assert build(worker, library, second, "resume")["indexed"] == 2


def test_never_auto_resume_after_binding_change(worker, library):
    backend = Backend()
    backend.block = "b.wav"
    worker.control(library, backend, "start")
    assert backend.entered.wait(5)
    worker.close()
    newer = Backend()
    newer.revision = "new"
    fresh = BackgroundIndex(library.workspace)
    try:
        fresh.resume(lambda folders: (library, newer))
        assert fresh.control(library, newer, "status")["state"] == "idle"
        assert not newer.calls
    finally:
        fresh.close()


def test_many_readers_share_one_writer(worker, library):
    from concurrent.futures import ThreadPoolExecutor

    backend = Backend()
    backend.block = "b.wav"
    worker.control(library, backend, "start")
    assert backend.entered.wait(5)
    with ThreadPoolExecutor(max_workers=5) as pool:
        reports = list(pool.map(lambda _: worker.search(library, backend, "tap", 1), range(25)))
    assert all(r["indexed"] == 1 and r["partial"] and len(r["results"]) == 1 for r in reports)
    assert all(r["progress_bar"] == "[##########----------] 1/2" for r in reports)
    assert backend.calls == ["A.wav", "b.wav"]
    backend.release.set()
    assert wait(worker, library, backend)["progress_percent"] == 100


def test_renamed_recording_and_scope_isolation(worker, library):
    backend = Backend()
    folder = library.workspace.root / "sfxs"
    (folder / "group").mkdir()
    (folder / "group" / "tap.wav").touch()
    sub = LocalSFX(library.workspace, ["sfxs/group"])
    assert build(worker, library, backend)["indexed"] == 3
    assert build(worker, sub, backend)["indexed"] == 1
    (folder / "A.wav").rename(folder / "renamed.wav")
    assert build(worker, library, backend, "refresh")["reused"] == 2
    assert worker.control(sub, backend, "status")["indexed"] == 1
    assert {r["title"] for r in worker.search(library, backend, "air", 5)["results"]} == {
        "tap",
        "b",
        "renamed",
    }


def test_skips_never_count_as_searchable(worker, library):
    for path in (library.workspace.root / "sfxs").glob("*.wav"):
        path.write_bytes(b"bad")
    backend = Backend()
    status = build(worker, library, backend)
    assert status["processed"] == status["skipped_count"] == 2
    assert not status["search_available"] and not status["indexed_windows"]
    assert worker.search(library, backend, "air", 1)["results"] == []


def test_fingerprint_lazily_before_new_file(worker, library, monkeypatch):
    backend = Backend()
    backend.block = "A.wav"
    visited = []
    signature = sfx_background.source_signature

    def record(path):
        visited.append(path.name)
        return signature(path)

    monkeypatch.setattr(sfx_background, "source_signature", record)
    worker.control(library, backend, "start")
    assert backend.entered.wait(5)
    assert visited == ["A.wav"]
    backend.release.set()
    wait(worker, library, backend)


def test_unknown_control_is_rejected(worker, library):
    with pytest.raises(ValueError, match="Unknown"):
        worker.control(library, Backend(), "delete")


@pytest.mark.parametrize("payload", [None, b"{", b"null", b'{"projection_dim": 0}'])
def test_incomplete_model_diagnostic(library, monkeypatch, payload):
    from clipflow.application.editing.sound_search import ClapBackend

    model = library.workspace.root / "model"
    model.mkdir()
    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(model))
    (model / "weights.bin").touch()
    if payload is not None:
        (model / "config.json").write_bytes(payload)
    with pytest.raises(ValueError, match="CLAP"):
        ClapBackend(library.workspace)


def test_job_failure_does_not_disable_other_libraries(worker, library, monkeypatch):
    first = Backend()
    second = Backend()
    second.revision = "other"

    def fail(path, check):
        raise RuntimeError("inference failed")

    monkeypatch.setattr(first, "audio", fail)
    worker.control(library, first, "start")
    assert "inference failed" in wait(worker, library, first, "failed")["error"]
    assert build(worker, library, second)["indexed"] == 2
    assert worker.search(library, first, "click", 2)["state"] == "failed"
    assert worker.search(library, second, "click", 2)["state"] == "ready"


def test_only_complete_files_are_visible(worker, library):
    backend = Backend()
    backend.block = "b.wav"
    worker.control(library, backend, "start")
    assert backend.entered.wait(5)
    for _ in range(3):
        result = worker.search(library, backend, "tap", 10)
        assert result["processed"] == result["indexed_windows"] == len(result["results"]) == 1
        assert result["catalog_total"] == 2
    backend.release.set()
    wait(worker, library, backend)
    assert worker.search(library, backend, "tap", 10)["indexed_windows"] == 2


def test_refresh_between_final_commit_and_lock_release(worker, library, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    backend = Backend()
    committed, release, waiting = Event(), Event(), Event()
    original_build = sfx_background._build
    original_wait = worker._guard.wait

    def hold(*args):
        original_build(*args)
        committed.set()
        release.wait(5)

    def observe_wait(*args):
        waiting.set()
        return original_wait(*args)

    monkeypatch.setattr(sfx_background, "_build", hold)
    monkeypatch.setattr(worker._guard, "wait", observe_wait)
    worker.control(library, backend, "start")
    assert committed.wait(5)
    (library.workspace.root / "sfxs/new.wav").touch()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker.control, library, backend, "refresh")
        try:
            assert waiting.wait(3)
        finally:
            release.set()
        assert future.result(timeout=5)["state"] == "queued"
    assert wait(worker, library, backend)["indexed"] == 3
