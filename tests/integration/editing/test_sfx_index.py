"""Check the sound effects index: metadata, windows and storage."""

import math
import sqlite3
import subprocess

import numpy as np
import pytest

from clipflow.core.workspace import Workspace
from clipflow.sound.mix.accents import RATE
from clipflow.sound.sfx.indexing import clap_audio as win
from clipflow.sound.sfx.indexing.index_store import (
    open_index,
    publish,
    read_entries,
    version,
)
from clipflow.sound.sfx.indexing.retrieval import Snapshot, hybrid_top
from clipflow.sound.sfx.metadata import credits
from clipflow.sound.sfx.registry import LocalSFX


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_CACHE_DIR", raising=False)
    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    return Workspace(tmp_path)


def test_atomic_delta_and_stale_writer(workspace):
    with open_index(workspace) as db, open_index(workspace) as other:
        row = ("wind.wav", "abc", None, "ValueError")
        publish(db, "a", 0, [row], [])
        publish(other, "b", 0, [row], [])
        with pytest.raises(RuntimeError, match="changed"):
            publish(other, "a", 0, [], ["wind.wav"])
        with pytest.raises(sqlite3.IntegrityError):
            publish(db, "a", 1, [("bad", "s", b"x", "both")], ["wind.wav"])
        assert version(db, "a")[0] == 1
        assert read_entries(db, "a", 2)[1]["wind.wav"][2] == "ValueError"
        publish(db, "a", 1, [], ["wind.wav"])
        assert read_entries(other, "a", 2)[1] == {}
        assert "wind.wav" in read_entries(other, "b", 2)[1]
        assert other.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_join_and_filter(tmp_path):
    names = [f"sfx/{i}/same.wav" for i in range(12)]
    local = LocalSFX(Workspace(tmp_path), ["sfx"])
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.touch()
    table = tmp_path / "sfx/11/CREDITS.csv"
    header = "path,sound_id,author,license,tags,labels,title\n"
    table.write_text(header + "same.wav,7,Lee,CC0,storm;boom,Rolling_thunder,storm\n")
    (tmp_path / "sfx/10/CREDITS.csv").write_text(
        "path,keywords,caption_5\nsame.wav,rain;sky,heavy downpour\n../11/same.wav,sky,wrong\n"
    )
    snapshot = Snapshot(tuple(names), tuple(names), np.ones((12, 1)), (), (1, 1))
    vector = np.ones(1)

    def result(query, tags=None):
        records = credits(local, snapshot.paths)
        return [r for r, _ in hybrid_top(snapshot, vector, query, 5, records, tags)]

    assert result("heavy downpour")[0]["path"] == names[10]
    (hit,) = result("storm", ["ROLLING Thunder", "boom"])
    assert (hit["path"], hit["author"], hit["sound_id"], hit["license"]) == (names[11], "Lee", "7", "CC0")
    assert result("storm")[0]["path"] == names[11]
    assert result("sky", ["rain", "boom"]) == []
    table.write_text(header + "same.wav,8,Kim,CC0,wind,leaves,autumn\n")
    assert result("storm", ["boom"]) == []
    assert result("wind")[0]["sound_id"] == "8"
    table.write_text(header + "same.wav,8,Kim,CC0,wind,,\nsame.wav,9,Lee,CC0,wind,,\n")
    assert result("wind", ["wind"]) == []
    table.unlink()
    assert result("storm")[0]["path"] == names[0]


def test_wav_decoder_fallback_keeps_offsets_and_resamples(tmp_path, monkeypatch):
    import soundfile as sf

    path = tmp_path / "sample.WAV"
    sf.write(path, np.repeat([0.0, 0.5, -0.5], 44100), 44100)

    def fail(*args):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(win, "decode_excerpt", fail)
    frames = list(win._frames(path, lambda: None))
    assert len(frames) == 1
    assert len(frames[0][1]) == 3 * RATE
    block = win._wav_block(path, RATE, RATE + 1)
    assert block.shape == (RATE + 1, 2)
    assert np.allclose(block[100:-100], frames[0][1][RATE + 100 : 2 * RATE - 99, None], atol=1e-5)


def _audio(monkeypatch, length, channels=None):
    calls = []

    def decode(path, start, duration):
        left, size = round(start * RATE), round(duration * RATE)
        calls.append((left, size))
        if channels is not None:
            return channels[left : left + size]
        return np.ones((min(length - left, size), 2), dtype=np.float32)

    monkeypatch.setattr(win, "decode_excerpt", decode)
    return calls


@pytest.mark.parametrize(
    "n",
    [
        3024000,
    ],
)
def test_exact_coverage(monkeypatch, n):
    calls = _audio(monkeypatch, n)
    frames = [(a, a + len(x), short) for a, x, short in win._frames(None, lambda: None)]
    assert frames[0][0] == 0 and frames[-1][1] == n
    assert len(calls) == 1 + max(0, math.ceil((n - win.BLOCK - win.WIDTH) / win.BLOCK))
    if n <= win.SHORT:
        assert frames == [(0, n, True)]
    else:
        assert len(frames) == 1 + math.ceil((n - win.WIDTH) / win.HOP)
        assert all(b - a == win.WIDTH and not short for a, b, short in frames)
        assert all(0 < b[0] - a[0] <= win.HOP for a, b in zip(frames, frames[1:]))


def test_batch_sizes_and_nonzero_tail(monkeypatch):
    calls = _audio(monkeypatch, int(11.25 * RATE))
    sizes = []

    def encode(batch):
        sizes.append(len(batch))
        return np.tile([1, 0], (len(batch), 1))

    result, hit = win.analyse(None, encode, lambda: None)
    assert sizes == [4, 4, 3] and not hit and len(calls) == 1
    np.testing.assert_array_equal(win.unpack(win.pack(result, 2), 2).spans, result.spans)


def test_short_cache_and_antiphase(monkeypatch):
    pcm = np.ones((99, 2), dtype=np.float32)
    _audio(monkeypatch, len(pcm), pcm)

    def cached(x):
        return np.array([0, 1]), True

    result, hit = win.analyse(None, None, lambda: None, cached)
    assert hit and result.spans.tolist() == [[0, 99, 49]]
    pcm[:, 1] *= -1
    with pytest.raises(win.SilentRecording):
        win.analyse(None, None, lambda: None, cached)
