"""Verify one bounded BandIt retry without requiring a GPU or downloading weights."""

import numpy as np
import pytest

from clipflow.effects.adapters.bandit import BanditEffectsSeparator


@pytest.mark.parametrize("method", ["effects", "stems"])
def test_cuda_retry_discards_model_and_restarts_excerpt(monkeypatch, caplog, method):
    engine = BanditEffectsSeparator()
    audio = np.zeros((16, 2), dtype=np.float32)
    attempts = []

    def attempt(samples, names):
        assert samples is audio
        attempts.append(tuple(names))
        if len(attempts) == 1:
            engine._device = "cuda"
            engine._model = object()
            raise RuntimeError("CUDA out of memory")
        assert engine._device == "cpu" and engine._force_cpu and engine._model is None
        return dict.fromkeys(names, samples)

    monkeypatch.setattr(engine, "_separate_once", attempt)
    call = getattr(engine, method)
    result = call(audio)
    assert (result if method == "effects" else result["speech"]) is audio
    call(audio)
    assert len(attempts) == 3 and attempts[0] == attempts[1] == attempts[2]
    assert caplog.text.count("BandIt CPU fallback") == 1


@pytest.mark.parametrize("device,reason,expected", [
    ("cuda", "missing weights", ["cuda"]),
    ("cpu", "CUDA out of memory", ["cpu"]),
    ("cuda", "CUDA out of memory", ["cuda", "cpu"]),
])
def test_unrelated_errors_and_cpu_failure_propagate(monkeypatch, device, reason, expected):
    engine = BanditEffectsSeparator()
    engine._device = device
    calls = []

    def attempt(samples, names):
        calls.append(engine._device)
        raise RuntimeError(reason if len(calls) == 1 else "CPU failed")

    monkeypatch.setattr(engine, "_separate_once", attempt)
    with pytest.raises(RuntimeError, match="CPU failed" if len(expected) == 2 else reason):
        engine.stems(np.zeros((16, 2)))
    assert calls == expected
