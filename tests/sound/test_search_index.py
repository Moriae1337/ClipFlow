import math

import numpy as np
import pytest

from clipflow.sound.audio import RATE
from clipflow.sound.search import clap as win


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


@pytest.mark.parametrize("n", [3024000, win.SHORT])
def test_exact_coverage(monkeypatch, n):
    calls = _audio(monkeypatch, n)
    frames = [(a, a + len(x)) for a, x in win._frames(None)]
    assert frames[0][0] == 0 and frames[-1][1] == n
    assert len(calls) == 1 + max(0, math.ceil((n - win.BLOCK - win.WIDTH) / win.BLOCK))
    if n <= win.SHORT:
        assert frames == [(0, n)]
    else:
        assert len(frames) == 1 + math.ceil((n - win.WIDTH) / win.HOP)
        assert all(b - a == win.WIDTH for a, b in frames)
        assert all(0 < b[0] - a[0] <= win.HOP for a, b in zip(frames, frames[1:]))
