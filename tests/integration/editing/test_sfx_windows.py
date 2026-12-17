"""Verify source-relative SFX windowing, batch limits and frame-level diagnostics."""

import math
import shutil
import subprocess

import numpy as np
import pytest

from clipflow.application.editing import sfx_windows as win
from clipflow.application.editing.sfx_retrieval import Snapshot, hybrid_top
from clipflow.rendering.sfx import RATE


def test_wav_decoder_fallback_keeps_offsets_and_resamples(tmp_path, monkeypatch):
    import soundfile as sf

    path = tmp_path / "sample.WAV"
    sf.write(path, np.repeat([0.0, 0.5, -0.5], 44100), 44100)

    def fail(*args):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(win, "_decode", fail)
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

    monkeypatch.setattr(win, "_decode", decode)
    return calls


@pytest.mark.parametrize(
    "n",
    [
        1,
        2399,
        2400,
        48000,
        479999,
        480000,
        480001,
        528000,
        539999,
        960000,
        1440000,
        2976000,
        2976001,
        3024000,
        5856200,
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


def test_skip_silence_without_losing_late_click(monkeypatch):
    pcm = np.zeros((RATE * 12, 2), dtype=np.float32)
    _audio(monkeypatch, len(pcm), pcm)
    with pytest.raises(win.SilentRecording):
        win.analyse(None, lambda _: pytest.fail("silent batch"), lambda: None)
    pcm[-1] = 1
    result, _ = win.analyse(None, lambda batch: [[1, 0]], lambda: None)
    assert result.spans.tolist() == [[10 * RATE, 12 * RATE, 12 * RATE - 1200]]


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


@pytest.mark.parametrize("data", [b"", b"x", None, bytes(32)])
def test_invalid_blob(data):
    with pytest.raises(ValueError):
        win.unpack(data, 2)


@pytest.mark.parametrize(
    "start,end,peak", [(-1, 2, 0), (1, 1, 1), (0, 3, 3), (0, win.SHORT + 1, 1), (7, 10, 5)]
)
def test_invalid_span(start, end, peak):
    record = win.Windows(np.array([[1, 0]]), np.array([[start, end, peak]]))
    with pytest.raises(ValueError):
        win.unpack(win.pack(record, 2), 2)


def test_group_before_top_ten_and_stable_ties():
    vectors = np.array([[1, 0]] * 12 + [[0, 1]], dtype=np.float32)
    spans = np.array([[i * RATE, (i + 2) * RATE, (i + 1) * RATE] for i in range(12)] + [[0, 100, 50]])
    snap = Snapshot(("long.wav", "tap.wav"), ("a", "b"), vectors, (), (1, 0), np.array([0, 12]), spans)
    result = hybrid_top(snap, np.array([1, 0]), "tap", 10)
    assert [r["path"] for r, _ in result] == ["tap.wav", "long.wav"]
    assert result[1][0]["best_window"] == {"start": 0, "end": 2}
    assert result[1][0]["local_peak"] == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_real_wav_tail_at_unaligned_end(tmp_path):
    sf = pytest.importorskip("soundfile")
    path = tmp_path / "tail.wav"
    pcm = np.zeros(44100 * 11 + 11025, dtype=np.float32)
    pcm[-441:] = 0.2
    sf.write(path, pcm, 44100)
    features, _ = win.analyse(path, lambda xs: np.tile([0, 1], (len(xs), 1)), lambda: None)
    assert features.spans.shape == (1, 3)
    assert features.spans[0, 0] == round(9.25 * RATE)
    assert features.spans[0, 1] == round(11.25 * RATE)
    assert 11.2 < features.spans[0, 2] / RATE < 11.25
