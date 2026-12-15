"""Check graph math and hard bounds without media dependencies."""

import numpy as np
import pytest

from clipflow.contracts.audio_dsp import AudioDSP
from clipflow.rendering import audio_dsp


def graph(*nodes):
    return AudioDSP(format="clipflow.audio-dsp/1", nodes=list(nodes))


@pytest.mark.parametrize(
    "nodes",
    [
        [],
        [{"op": "abs", "source": 0}] * 17,
        [{"op": "abs", "source": True}],
        [{"op": "abs", "source": -1}],
        [{"op": "abs", "source": 1}],
        [{"op": "add", "source": 0, "other": 2}],
        [{"op": "delay", "source": 0, "frames": 4097}],
        [{"op": "mean", "source": 0, "frames": 0}],
        [{"op": "plugin", "source": 0}],
        [{"op": "abs", "source": 0, "path": "file"}],
        *[[{"op": "scale", "source": 0, "factor": v}] for v in (np.nan, np.inf, 9, "2", True)],
    ],
)
def test_invalid_graph(nodes):
    with pytest.raises(ValueError):
        graph(*nodes)


def test_parallel_difference_and_channel_isolation():
    recipe = graph(
        dict(op="delay", source=0, frames=1),
        dict(op="scale", source=1, factor=-1),
        dict(op="add", source=0, other=2),
    )
    signal = np.array([[1000, 0], [0, 0], [0, -500]], dtype="<i2")
    raw, report = audio_dsp.process_pcm(signal.tobytes(), 2, 8000, recipe)
    assert np.frombuffer(raw, "<i2").tolist() == [1000, 0, -1000, 0, 0, -500]
    assert report["gain"] == 1


def test_limiter_and_intermediate_overflow():
    nodes = [dict(op="scale", source=i, factor=8) for i in range(3)]
    raw = np.array([-32768, 16384], dtype="<i2").tobytes()
    result, report = audio_dsp.process_pcm(raw, 2, 8000, graph(*nodes[:2]))
    assert report["gain"] == 0.95 / 64
    assert np.frombuffer(result, "<i2").tolist() == [-31130, 15565]
    with pytest.raises(ValueError, match="Node 3"):
        audio_dsp.process_pcm(raw, 2, 8000, graph(*nodes))


def test_maximum_work_and_timeout(monkeypatch):
    recipe = graph(*(dict(op="mean", source=i, frames=4096) for i in range(16)))
    pcm = bytes(48000 * 3 * 4)
    assert audio_dsp.process_pcm(pcm, 2, 48000, recipe)[0] == pcm
    for data, channels, rate in [
        (pcm + bytes(4), 2, 48000),
        (pcm, 3, 48000),
        (pcm, 2, 48001),
        (b"", 1, 8000),
        (b"x", 1, 8000),
    ]:
        with pytest.raises(ValueError):
            audio_dsp.process_pcm(data, channels, rate, recipe)
    monkeypatch.setattr(audio_dsp, "monotonic", iter([1, 4]).__next__)
    with pytest.raises(TimeoutError):
        audio_dsp.process_pcm(pcm, 2, 48000, recipe)
