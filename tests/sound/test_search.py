import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from clipflow.core.workspace import Workspace
from clipflow.sound.search import index as index_build
from clipflow.sound.search import search as sfx_search
from clipflow.sound.search.clap import Windows
from clipflow.sound.search.index import index_scope
from clipflow.sound.search.library import LocalSFX
from clipflow.sound.search.search import index_status, rank_sfx, search_index, update_index


def test_own_sounds_lead_but_the_shared_library_keeps_half_of_the_answer(tmp_path, monkeypatch, choose_project_folder):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data/sfxs").mkdir(parents=True)
    (tmp_path / "mine").mkdir()
    folder = choose_project_folder(tmp_path / "mine")
    found = {folder: 4, "shared:sfx": 4}

    def search(local, backend, query, limit, refresh, *tags):
        name, = local.folders  # Each library keeps its own index.
        return dict(state="indexing" if name == folder else "ready", partial=name == folder, matched=found[name],
                    results=[dict(path=f"{name}/{i}.wav") for i in range(found[name])][:limit], skipped=[])

    def search_hits():
        return rank_sfx(Workspace(tmp_path), "hit", None, 4)

    monkeypatch.setattr(sfx_search, "ClapBackend", lambda ws: object())
    monkeypatch.setattr(sfx_search, "search_index", search)
    report = search_hits()
    assert [r["path"] for r in report["results"]] == [folder + "/0.wav", folder + "/1.wav",
                                                      "shared:sfx/0.wav", "shared:sfx/1.wav"]
    assert (report["state"], report["partial"], report["matched"]) == ("indexing", True, 8)
    found["shared:sfx"] = 1
    assert len(search_hits()["results"]) == 4
    choose_project_folder(None)
    assert [r["path"] for r in search_hits()["results"]] == ["shared:sfx/0.wav"]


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

    def audio(self, path):
        self.calls.append(path.name)
        if path.name == "b.wav" and self.before_second:
            self.before_second()
        if path.read_bytes() == b"bad":
            raise ValueError("bad recording")
        return feature([1, 0])

    def text(self, query):
        return np.array([1, 0], dtype=np.float32)


def feature(v):
    return Windows(np.array([v], dtype=np.float32), np.array([[0, 12, 6]]))


@pytest.fixture(autouse=True)
def passes(monkeypatch):
    """Record started processes, which stay alive until `build` finishes their work."""
    started = []
    monkeypatch.setattr(sfx_search, "_STARTED", {})
    monkeypatch.setattr(sfx_search, "_SNAPSHOTS", {})
    monkeypatch.setattr(sfx_search, "_start",
                        lambda ws, scope: started.append(scope) or SimpleNamespace(poll=lambda: None))
    return started


def build(library, backend, *, refresh=True):
    """Request a pass and run it here with the test backend."""
    update_index(library, backend, refresh=refresh)
    ws = library.workspace
    scope, _ = index_scope(library, backend)
    with (patch.object(index_build, "ClapBackend", return_value=backend),
          patch.object(index_build, "LocalSFX", return_value=library)):
        index_build.main(str(ws.root), scope)
    sfx_search._STARTED.pop(scope, None)
    return index_status(library, backend)


def test_refresh_and_deletion_of_selected_file(library):
    backend = Backend()
    build(library, backend)
    args = (library, backend, "air", 1)
    hit = search_index(*args)["results"][0]
    assert (hit["provider"], hit["title"], hit["path"], hit["license"]) == ("local", "A", "sfxs/A.wav", None)
    (library.workspace.root / "sfxs/A.wav").unlink()
    report = search_index(*args)
    assert report["partial"] and not report["results"]
    build(library, backend, refresh=False)
    assert search_index(*args)["results"][0]["path"] == "sfxs/b.wav"
    (library.workspace.root / "sfxs/c.wav").touch()
    assert build(library, backend)["catalog_total"] == 2
    assert backend.calls == ["A.wav", "b.wav", "c.wav"]


def test_failed_scan_and_mid_refresh_change_preserve_valid_files(library, monkeypatch):
    backend = Backend()
    first = build(library, backend)
    with monkeypatch.context() as patch:

        def fail(folder, *, onerror):
            onerror(PermissionError("denied"))

        patch.setattr(os, "walk", fail)
        failed = build(library, backend)
        assert failed["state"] == "failed"
        assert "PermissionError" in failed["error"] and failed["indexed"] == first["indexed"]
    (library.workspace.root / "sfxs/c.wav").touch()

    def change(path):
        path.write_bytes(b"changed")
        return feature([1, 0])

    monkeypatch.setattr(backend, "audio", change)
    assert "changed" in build(library, backend)["error"]
    report = search_index(library, backend, "air", 5)
    assert report["matched"] == 2 and report["partial"]


def test_shared_vectors_follow_source_and_model_across_projects(library, tmp_path, monkeypatch):
    import clipflow.core.workspace as workspace

    folder = tmp_path / "sfxs"
    monkeypatch.setattr(workspace, "asset_directory", lambda kind: folder)
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    backend = Backend()
    assert build(LocalSFX(library.workspace, ["shared:sfx"]), backend)["indexed"] == 2
    other = tmp_path / "other"
    other.mkdir()
    local = LocalSFX(Workspace(other), ["shared:sfx"])
    # Another project searches the finished index at once, without a pass of its own.
    report = search_index(local, backend, "air", 5)
    assert report["state"] == "ready" and report["matched"] == 2 and not report["partial"]
    backend.calls.clear()
    (folder / "b.wav").write_bytes(b"changed")
    assert build(local, backend)["reused"] == 1
    assert backend.calls == ["b.wav"]
    # Neither a project folder nor a moved library recomputes the shared sounds.
    (other / "sfxs").mkdir()
    (other / "sfxs/own.wav").write_bytes(b"own")
    backend.calls.clear()
    both = LocalSFX(local.workspace, ["sfxs", "shared:sfx"])
    assert build(both, backend)["indexed"] == 3
    assert backend.calls == ["own.wav"]
    folder = folder.rename(tmp_path / "moved")
    backend.calls.clear()
    assert build(local, backend)["reused"] == 2 and not backend.calls
    backend.revision = "different"
    assert build(local, backend)["reused"] == 0
