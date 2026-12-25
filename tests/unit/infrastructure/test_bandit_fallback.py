"""Verify one bounded BandIt retry without requiring a GPU or downloading weights."""

import numpy as np
import pytest

from clipflow.sound.bandit import BanditEffectsSeparator


@pytest.mark.parametrize("method", ["effects"])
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
        ("cpu", "CUDA out of memory", ["cpu"]),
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


@pytest.mark.parametrize("samples", [1000])
def test_padding_only_chunks_are_skipped_without_changing_the_stems(monkeypatch, samples):
    torch = pytest.importorskip("torch")
    from clipflow.sound import bandit

    engine = BanditEffectsSeparator()
    starts = []

    def model(part):
        starts.append(part)
        return torch.stack([part[0] * gain for gain in (0.2, 0.3, 0.5)])[None]

    monkeypatch.setattr(engine, "_load", lambda: model)
    audio = np.random.default_rng(1).standard_normal((samples, 2)).astype(np.float32)
    stems = engine.stems(audio)
    for name, gain in (("speech", 0.2), ("music", 0.3), ("effects", 0.5)):
        assert stems[name].shape == audio.shape
        np.testing.assert_allclose(stems[name], audio * gain, atol=1e-5)
    step = bandit.CHUNK // bandit.OVERLAP
    assert len(starts) == 3 + -(-samples // step)
    assert all(part.abs().sum() > 0 for part in starts[3:])


@pytest.mark.parametrize("samples", [1000, 200000])
def test_paired_chunks_keep_their_places(monkeypatch, samples):
    torch = pytest.importorskip("torch")
    engine = BanditEffectsSeparator()
    sizes = []

    def model(parts):
        sizes.append(len(parts))
        return torch.stack([parts * gain for gain in (0.2, 0.3, 0.5)], dim=1)

    monkeypatch.setattr(engine, "_load", lambda: model)
    monkeypatch.setattr(engine, "_chunks_at_once", lambda: 2)
    audio = np.random.default_rng(2).standard_normal((samples, 2)).astype(np.float32)
    np.testing.assert_allclose(engine.stems(audio)["effects"], audio * 0.5, atol=1e-5)
    assert set(sizes[:-1]) == {2} and sizes[-1] in (1, 2)
