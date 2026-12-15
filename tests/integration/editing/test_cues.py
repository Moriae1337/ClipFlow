"""Controlled comparisons for local editorial diagnostics."""

import shutil

import numpy as np
import pytest

from clipflow.application.editing.cues import _events, _motion, rank_sfx
from clipflow.application.mcp.local_sfx import LocalSFX
from clipflow.application.mcp.workspace import Workspace


def test_local_music_gate():
    pcm = np.zeros((8 * 48000, 2), dtype=np.float32)
    for second in range(1, 8):
        pcm[second * 48000 : second * 48000 + 960] = 0.01 if second < 7 else 1
    assert len(_events(pcm, 0)["attacks"]) == 1
    assert [a["at"] for a in _events(pcm, 2, adaptive=True)["attacks"]] == list(range(3, 10))
    assert not _events(pcm * 0, 0, adaptive=True)["attacks"]
    noise = np.random.default_rng(13).normal(0, 0.000002, pcm.shape)
    assert not _events(noise, 0, adaptive=True)["attacks"]


def test_persistence():
    t = np.arange(5 * 48000) / 48000
    wave = np.sin(t * 2 * np.pi * 80)
    x = wave * np.where(
        (t >= 1) & (t < 1.01), 0.95, np.where(t >= 3, 0.4, np.where(t >= 1.5, (t - 1.5) * 0.1, 0))
    )
    pcm = np.column_stack([x, x])
    baseline, full = [_events(pcm, 0, p) for p in (False, True)]
    print(baseline["drops"][0], full["drops"][0], full["pauses"])
    assert baseline["drops"][0]["at"] == 1
    assert abs(full["drops"][0]["at"] - 3) < 0.1
    assert full["drops"][0]["buildup"]
    assert full["pauses"][0] == dict(start=0, end=1)


@pytest.fixture
def local_models(monkeypatch):
    for key in ("CLIPFLOW_CLAP_DIR", "CLIPFLOW_MODELS_DIR", "CLIPFLOW_DATA_DIR"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_synonyms(tmp_path, monkeypatch, local_models):
    sf = pytest.importorskip("soundfile")
    monkeypatch.delenv("CLIPFLOW_SFX_CONFIG", raising=False)
    ws = Workspace(tmp_path)
    folder = tmp_path / "sounds"
    folder.mkdir()
    for label, hz in [("a_hit", 4000), ("b_impact", 80)]:
        sf.write(folder / (label + ".wav"), 0.5 * np.sin(2 * np.pi * np.arange(48000) * hz / 48000), 48000)
    q = "низький удар"
    assert not LocalSFX(ws, ["sounds"]).search(q, 1, 10)[0]
    plain, ranked = [rank_sfx(ws, q, ["sounds"], spectral=s) for s in (False, True)]
    print(plain, ranked)
    assert plain["matched"] == 2 and plain["results"][0]["title"] == "a_hit"
    assert ranked["results"][0]["title"] == "b_impact"
    (folder / "c_hit.wav").write_bytes(b"not audio")
    assert rank_sfx(ws, q, ["sounds"], method="legacy")["skipped"][0]["path"] == "sounds/c_hit.wav"


def test_hybrid_ranks_beyond_10000(tmp_path, monkeypatch):
    from clipflow.application.editing import sound_search

    paths = [f"sfxs/{i:05}.wav" for i in range(10230)]
    paths.append("sfxs/target.wav")

    monkeypatch.setattr(
        LocalSFX, "_matching_paths", lambda self, query: paths
    )

    def score(ws, query, rows, more, limit):
        assert len(rows) == 10231
        assert not more
        assert limit == 10
        return {
            "results": [rows[-1]],
            "matched": len(rows),
            "truncated": more,
        }

    monkeypatch.setattr(sound_search, "semantic_search", score)

    report = rank_sfx(
        Workspace(tmp_path), "target", ["sfxs"],
        limit=1, method="hybrid",
    )

    assert report["results"][0]["path"] == "sfxs/target.wav"
    assert report["matched"] == 10231
    assert not report["truncated"]


def test_shared_clap_snapshot(tmp_path, monkeypatch, local_models):
    from clipflow.application.editing import sound_search

    root = tmp_path / "project"
    root.mkdir()
    ws = Workspace(root)
    folder = tmp_path / "models" / "clap"
    folder.mkdir(parents=True)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path))
    assert sound_search.model_directory(ws) == folder
    with pytest.raises(ValueError, match="CLAP"):
        rank_sfx(ws, "wind", ["."], method="hybrid")
    try:
        (folder / "config.json").symlink_to(tmp_path / "outside.json")
    except OSError:
        pytest.skip("Creating symlinks is unavailable")
    with pytest.raises(ValueError, match="inside the model directory"):
        rank_sfx(ws, "wind", ["."], method="semantic")


def test_sound_backend_and_cache(tmp_path, monkeypatch, local_models):
    from clipflow.application.editing import sound_search

    monkeypatch.delenv("CLIPFLOW_SFX_CONFIG", raising=False)
    monkeypatch.delenv("CLIPFLOW_CACHE_DIR", raising=False)
    ws = Workspace(tmp_path)
    source = tmp_path / "123.wav"
    source.write_bytes(b"a")
    with pytest.raises(ValueError, match="CLAP|clap"):
        rank_sfx(ws, "wind", ["."], method="semantic")
    with pytest.raises(ValueError, match="auto"):
        rank_sfx(ws, "wind", ["."], method="bogus")
    sound_search.model_directory(ws).mkdir(parents=True)
    monkeypatch.setattr(sound_search, "semantic_search", lambda ws, q, rows, more, n: rows)
    assert rank_sfx(ws, "wind", ["."])[0]["path"] == "123.wav"

    def candidates(ws, q, rows, more, n):
        titles = ["a click", "camera B", "camera A", "camera camera"]
        return dict(results=[dict(title=t) for t in titles[:n]])

    monkeypatch.setattr(sound_search, "semantic_search", candidates)
    report = rank_sfx(ws, "a camera shutter", ["."], method="hybrid", limit=1)
    assert report["results"] == [dict(title="camera B", title_hits=1)]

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
    from clipflow.application.editing.shot_activity import review_registration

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
