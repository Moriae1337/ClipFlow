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


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_synonyms(tmp_path, monkeypatch):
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
