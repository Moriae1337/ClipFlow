"""Controlled comparisons for local editorial diagnostics."""

import numpy as np
import pytest

from clipflow.core.workspace import Workspace
from clipflow.sound.sfx.sound_cues import _motion, rank_sfx


@pytest.fixture
def local_models(monkeypatch):
    for key in ("CLIPFLOW_CLAP_DIR", "CLIPFLOW_MODELS_DIR", "CLIPFLOW_DATA_DIR"):
        monkeypatch.delenv(key, raising=False)


def test_rank_requires_clap_and_valid_query(tmp_path, monkeypatch, local_models):
    ws = Workspace(tmp_path)
    with pytest.raises(ValueError, match="download CLAP"):
        rank_sfx(ws, "wind", ["."])
    for query, limit in [("", 1), ("___", 1), ("wind", 0), ("wind", 11)]:
        with pytest.raises(ValueError, match="limit"):
            rank_sfx(ws, query, ["."], limit)


def test_shared_clap_snapshot(tmp_path, monkeypatch, local_models):
    from clipflow.sound.sfx import sound_search

    root = tmp_path / "project"
    root.mkdir()
    ws = Workspace(root)
    folder = tmp_path / "models" / "clap"
    folder.mkdir(parents=True)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path))
    assert sound_search.model_directory(ws) == folder
    with pytest.raises(ValueError, match="CLAP"):
        rank_sfx(ws, "wind", ["."])
    try:
        (folder / "config.json").symlink_to(tmp_path / "outside.json")
    except OSError:
        pytest.skip("Creating symlinks is unavailable")
    with pytest.raises(ValueError, match="inside the model directory"):
        rank_sfx(ws, "wind", ["."])


def test_sound_backend_and_cache(tmp_path, monkeypatch, local_models):
    from clipflow.sound.sfx import sound_search

    monkeypatch.delenv("CLIPFLOW_CACHE_DIR", raising=False)
    ws = Workspace(tmp_path)
    source = tmp_path / "123.wav"
    source.write_bytes(b"a")

    def embed(revision="r1"):
        return sound_search._embedding(ws, source, revision, 2, lambda _: [3, 4])

    vector, hit = embed()
    assert not hit
    np.testing.assert_allclose(vector, [0.6, 0.8])
    assert embed()[1]
    next((tmp_path / ".clipflow-cache" / "clap").glob("*.json")).write_text("invalid")
    assert not embed()[1]
    source.write_bytes(b"b")
    assert not embed()[1]
    assert not embed("r2")[1]


def test_motion():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    scene = rng.uniform(0, 255, (90, 160)).astype("float32")
    frames = [np.roll(scene, min(i, 8) * 3, axis=1) for i in range(14)]
    frames[11][36:54, 64:96] = 255
    frames[-1] = rng.uniform(0, 255, scene.shape).astype("float32")
    result = _motion([(i / 24, f) for i, f in enumerate(frames)], [0.4, 0.4, 0.6, 0.6])
    rows = result["frames"]
    print(
        result["contact_review_at"],
        [(round(r["dx_px"], 2), r["mouth_activity"], r["interpolation_review"]) for r in rows],
    )
    assert all(
        r["dx_px"] > 2.8 and r["raw_mouth_mae"] > 10 and r["mouth_activity"] is False for r in rows[:8]
    )
    assert rows[10]["mouth_activity"] and rows[-1]["interpolation_review"]
    assert abs(result["contact_review_at"] * 24 - 9) <= 1


def test_context_ignores_flicker_but_retains_local_changes():
    pytest.importorskip("cv2")
    scene = np.random.default_rng(1).uniform(10, 210, (100, 160)).astype("float32")
    pulse = scene.copy()
    pulse[25:75, 40:120] += 20
    spot = pulse.copy()
    spot[40:60, 64:96] = 255
    frames = list(enumerate([scene, pulse, spot, pulse, scene]))
    box = [0.4, 0.4, 0.6, 0.6]
    rows = _motion(frames, box, True)["frames"]
    assert [r["mouth_activity"] for r in rows] == [False, True, True, False]
    assert _motion(frames, [0, 0, 1, 1], True)["frames"][0]["mouth_activity"] is None
    assert "activity_threshold" not in _motion(frames, box)["frames"][0]


def test_adaptive_registration_flags_motion_and_abstains():
    from clipflow.sound.sfx.sound_cues import review_registration

    rows = [
        dict(
            registered=True,
            translation_response=1.0,
            speed_px_s=24.0,
            step_s=1 / 24,
            mouth_activity=True,
            acceleration_px_s2=20,
            interpolation_review=False,
        )
        for _ in range(8)
    ]
    rows[2]["speed_px_s"] = 100
    rows[5]["translation_response"] = 0.2
    review_registration(rows)
    assert [r["interpolation_review"] for r in rows] == [i in (2, 5) for i in range(8)]
    assert rows[5]["mouth_activity"] is None
    assert rows[5]["acceleration_px_s2"] is rows[6]["acceleration_px_s2"] is None


@pytest.mark.parametrize("first_batch", [0, 0.5, None])
def test_detached_search_waits_only_for_first_available_library(tmp_path, monkeypatch, first_batch):
    from clipflow.sound.sfx import registry, sound_cues, sound_search

    ws = Workspace(tmp_path)
    ws.detached_sfx = True
    waits, searches = [], []

    def status(local):
        found = local.folders == ["shared:sfx"] and first_batch is not None and sum(waits) >= first_batch
        return dict(state="indexing", partial=True, indexed=int(found))

    def control(local, backend, action):
        assert action == "status"
        return status(local)

    def search(local, query, limit, refresh, tags):
        searches.append((local.folders[0], refresh))
        assert (query, limit, tags) == ("crackle", 4, ["ice"])
        progress = status(local)
        hits = [{"path": "shared:sfx/ice.wav"}] if progress["indexed"] else []
        return dict(progress, results=hits, matched=len(hits), skipped=[])

    monkeypatch.setattr(registry, "default_folders", lambda: ["mine", "shared:sfx"])
    monkeypatch.setattr(sound_search, "ClapBackend", lambda ws: object())
    monkeypatch.setattr(sound_search.service(ws), "control", control)
    monkeypatch.setattr(sound_search, "search_index", search)
    monkeypatch.setattr(sound_cues, "monotonic", lambda: sum(waits))
    monkeypatch.setattr(sound_cues, "sleep", waits.append)
    result = rank_sfx(ws, "crackle", None, 4, refresh=True, tags=["ice"])
    assert sum(waits) == (3 if first_batch is None else first_batch)
    assert result["partial"] and result["matched"] == int(first_batch is not None)
    assert searches == [("mine", True), ("shared:sfx", True)] + ([("shared:sfx", False)] if first_batch else [])


@pytest.mark.parametrize("state", ["ready", "paused", "stopped", "failed"])
def test_partial_does_not_imply_indexing(tmp_path, monkeypatch, state):
    from clipflow.sound.sfx import sound_cues, sound_search

    ws = Workspace(tmp_path)
    ws.detached_sfx = True
    report = dict(state=state, partial=True, matched=0, results=[])
    monkeypatch.setattr(sound_search, "search_index", lambda *args: report)
    monkeypatch.setattr(sound_cues, "sleep", lambda seconds: pytest.fail("No active index"))
    assert rank_sfx(ws, "crackle", ["mine"]) == report


def test_own_sounds_lead_but_the_shared_library_keeps_half_of_the_answer(tmp_path, monkeypatch, choose_project_folder):
    from clipflow.core.workspace import Workspace
    from clipflow.sound.sfx import sound_cues, sound_search

    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data/sfxs").mkdir(parents=True)
    (tmp_path / "mine").mkdir()
    folder = choose_project_folder(tmp_path / "mine")
    found = {folder: 4, "shared:sfx": 4}

    def search(local, query, limit, refresh, *tags):
        name, = local.folders  # Each library keeps its own index.
        return dict(state="indexing" if name == folder else "ready", partial=name == folder, matched=found[name],
                    results=[dict(path=f"{name}/{i}.wav") for i in range(found[name])][:limit], skipped=[])

    monkeypatch.setattr(sound_search, "search_index", search)
    report = sound_cues.rank_sfx(Workspace(tmp_path), "hit", None, 4)
    assert [r["path"] for r in report["results"]] == [folder + "/0.wav", folder + "/1.wav",
                                                      "shared:sfx/0.wav", "shared:sfx/1.wav"]
    assert (report["state"], report["partial"], report["matched"]) == ("indexing", True, 8)
    found["shared:sfx"] = 1
    assert len(sound_cues.rank_sfx(Workspace(tmp_path), "hit", None, 4)["results"]) == 4
    choose_project_folder(None)
    assert [r["path"] for r in sound_cues.rank_sfx(Workspace(tmp_path), "hit", None, 4)["results"]] == ["shared:sfx/0.wav"]
