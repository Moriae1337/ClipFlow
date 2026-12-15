"""Exercise incremental search without loading neural models or production libraries."""

import os
from pathlib import Path

import numpy as np
import pytest

from clipflow.application.editing import sfx_retrieval
from clipflow.application.editing.sfx_index_store import open_index
from clipflow.application.editing.sfx_retrieval import Snapshot, SoundIndex, hybrid_top, retrieve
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


def _record(calls):
    def embed(path):
        calls.append(path.name)
        if path.read_bytes() == b"bad":
            raise ValueError("bad recording")
        return np.array([1, 0], dtype=np.float32), False

    return embed


def test_disk_memory_and_changes(library, monkeypatch):
    calls = []
    index = SoundIndex()
    args = (library, "model", 2, _record(calls))
    initial, hits, status = index.load(*args)
    assert (hits, status, calls) == (0, "refreshed", ["A.wav", "b.wav"])
    calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(library, "candidates", lambda: pytest.fail("unexpected scan"))
        assert index.load(*args)[1:] == (2, "memory")
        assert SoundIndex().load(*args)[1:] == (2, "disk")
    folder = library.workspace.root / "sfxs"
    (folder / "b.wav").write_bytes(b"changed")
    (folder / "new.wav").write_bytes(b"new")
    updated, hits, _ = SoundIndex().load(*args, refresh=True)
    assert hits == 1 and calls == ["new.wav", "b.wav"]
    assert updated.stamp[0] == initial.stamp[0] + 1
    assert index.load(*args)[1:] == (3, "disk")
    calls.clear()
    (folder / "A.wav").unlink()
    snapshot, hits, _ = index.load(*args, refresh=True)
    assert hits == 2 and not calls and "sfxs/A.wav" not in snapshot.paths
    assert index.load(library, "other", 2, _record(calls))[1] == 0
    assert calls == ["b.wav", "new.wav"]


def test_expiry_and_deletion_of_selected_file(library, monkeypatch):
    calls = []
    index = SoundIndex()
    args = (index, library, "model", np.array([1, 0]), _record(calls), "air", 1, False)
    report = retrieve(*args)
    assert report["results"][0]["path"] == "sfxs/A.wav"
    (library.workspace.root / "sfxs/A.wav").unlink()
    assert retrieve(*args)["results"][0]["path"] == "sfxs/b.wav"
    (library.workspace.root / "sfxs/c.wav").touch()
    monkeypatch.setattr(sfx_retrieval, "MAX_AGE_SECONDS", 0)
    assert retrieve(*args)["catalog_total"] == 2
    assert calls == ["A.wav", "b.wav", "c.wav"]


def test_corrupt_vector_and_skipped_file_retry(library):
    calls = []
    args = (library, "model", 2, _record(calls))
    (library.workspace.root / "sfxs/b.wav").write_bytes(b"bad")
    snapshot = SoundIndex().load(*args)[0]
    assert snapshot.skipped == (("sfxs/b.wav", "ValueError"),)
    calls.clear()
    assert SoundIndex().load(*args)[0].skipped == snapshot.skipped
    assert not calls
    with open_index(library.workspace) as db:
        db.execute("UPDATE sfx_entries SET vector=? WHERE error IS NULL", (b"short",))
        db.commit()
    restored = SoundIndex().load(*args)[0]
    assert restored.paths == ("sfxs/A.wav",) and calls == ["A.wav", "b.wav"]
    (library.workspace.root / "sfxs/b.wav").write_bytes(b"fixed")
    assert not SoundIndex().load(*args, refresh=True)[0].skipped


def test_failed_scan_and_mid_refresh_change_preserve_snapshot(library, monkeypatch):
    index = SoundIndex()
    args = (library, "model", 2, _record([]))
    first = index.load(*args)[0]
    with monkeypatch.context() as patch:
        def fail(folder, *, onerror):
            onerror(PermissionError("denied"))

        patch.setattr(os, "walk", fail)
        with pytest.raises(PermissionError):
            index.load(*args, refresh=True)
    (library.workspace.root / "sfxs/c.wav").touch()

    def change(path):
        path.write_bytes(b"changed")
        return np.array([1, 0]), False

    with pytest.raises(RuntimeError, match="changed"):
        index.load(library, "model", 2, change, refresh=True)
    assert SoundIndex().load(*args)[0].stamp == first.stamp


def test_shared_binding_change(library, tmp_path, monkeypatch):
    import clipflow.application.mcp.workspace as workspace

    local = LocalSFX(library.workspace, ["shared:sfx"])
    index = SoundIndex()
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / (name + ".wav")).touch()
        monkeypatch.setattr(workspace, "asset_directory", lambda kind, selected=folder: selected)
        snapshot = index.load(local, "model", 2, _record([]))[0]
        assert snapshot.paths == ("shared:sfx/" + name + ".wav",)


def test_top_ten_title_tiebreak_and_limit():
    titles = ["click", "camera B", "camera A", "camera camera"] + [str(i) for i in range(6)]
    paths = tuple(t + ".wav" for t in titles + ["camera shutter"])
    snapshot = Snapshot(paths, ("s",) * 11, np.ones((11, 1)), (), (1, 0))
    ranked = hybrid_top(snapshot, np.array([1]), "a camera shutter", 10)
    assert [row["title"] for row, _ in ranked[:3]] == titles[1:4]
    assert all(row["title_hits"] <= 1 for row, _ in ranked)
    assert hybrid_top(snapshot, np.array([1]), "a camera shutter", 1) == ranked[:1]


def test_complete_inventory_past_10000(library, monkeypatch):
    paths = [f"sfxs/{i:05}.wav" for i in range(10230)] + ["sfxs/target.wav"]
    monkeypatch.setattr(library, "_matching_paths", lambda query: paths)
    monkeypatch.setattr(library.workspace, "sound_effect", Path)
    monkeypatch.setattr(sfx_retrieval, "source_signature", str)

    def embed(path):
        return np.array([1, 0] if path.name == "target.wav" else [0, 1]), False

    args = (library, "model", np.array([1, 0]), embed, "target", 1, False)
    report = retrieve(SoundIndex(), *args)
    assert report["matched"] == report["catalog_total"] == 10231
    assert report["results"][0]["path"] == paths[-1]
    assert retrieve(SoundIndex(), *args)["cache_hits"] == 10231
