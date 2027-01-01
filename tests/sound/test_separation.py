from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.core.workspace import Workspace
from clipflow.sound.separation import separate as separation
from clipflow.sound.separation.bandit import MODEL_CONFIG, BanditEffectsSeparator


@pytest.fixture
def excerpt(tmp_path, monkeypatch):
    (tmp_path / "input.wav").touch()
    audio = np.zeros((441, 2), dtype=np.float32)
    audio[100, 0], audio[120, 1] = 0.5, -0.25
    calls = []

    def decode(path, start, duration, rate):
        calls.append("decode")
        assert (rate, start) == (44100, 1.5)
        assert duration == pytest.approx(0.01)
        return audio.copy()

    def demucs(x):
        calls.append("demucs")
        return x * 3

    monkeypatch.setattr(separation, "decode_excerpt", decode)
    monkeypatch.setattr("clipflow.sound.separation.bandit.BanditEffectsSeparator", lambda: pytest.fail("Unexpected BandIt call"))
    monkeypatch.setattr("clipflow.sound.separation.demucs.DemucsDialogueSeparator", lambda: SimpleNamespace(vocals=demucs))
    return Workspace(tmp_path), audio, calls


def test_demucs_preserves_excerpt_timing_and_samples(excerpt):
    from tests.helpers.compact import client, report

    workspace, audio, calls = excerpt
    report = report(client(workspace.root), "prepare_audio",
                    options=dict(path="input.wav", start=1.5, end=1.51, model="demucs"))
    expected = {"original": 1, "demucs_vocals": 3}
    assert calls == ["decode", "demucs"]
    assert report["stem_origin"] == 1.5
    assert report["samples"] == len(audio)
    assert report["stems"].keys() == expected.keys()
    for name, scale in expected.items():
        samples, rate = sf.read(workspace.root / report["stems"][name])
        assert rate == report["sample_rate"] == 44100
        np.testing.assert_array_equal(samples, audio * scale)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """Keep installed ONNX weights out of tests for the PyTorch path."""
    monkeypatch.setenv("CLIPFLOW_BANDIT_DIR", str(tmp_path))
    return BanditEffectsSeparator()


def test_cuda_retry_discards_model_and_restarts_excerpt(engine, monkeypatch, caplog):
    audio = np.zeros((16, 2), dtype=np.float32)
    attempts = []

    def attempt(samples):
        assert samples is audio
        attempts.append(engine._device)
        if len(attempts) == 1:
            engine._device = "cuda"
            engine._model = object()
            raise RuntimeError("CUDA out of memory")
        assert engine._device == "cpu" and engine._force_cpu and engine._model is None
        return {"speech": samples}

    monkeypatch.setattr(engine, "_separate_pytorch", attempt)
    assert engine.stems(audio)["speech"] is audio
    engine.stems(audio)
    assert attempts == ["cpu"] * 3
    assert caplog.text.count("BandIt CPU fallback") == 1


def test_bandit_preserves_stereo_channels_and_sample_count() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("librosa")
    from clipflow.sound.separation.bandit_model import MultiMaskMultiSourceBandSplitRNNSimple

    config = dict(MODEL_CONFIG, n_fft=64, hop_length=16, n_bands=4, n_sqm_modules=1,
                  emb_dim=4, rnn_dim=4, mlp_dim=8)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(67)
        model = MultiMaskMultiSourceBandSplitRNNSimple(**config).eval()
        audio = torch.randn(1, 2, 131)
        audio[:, 1] = 0
        stems = model(audio)
    assert stems.shape == (1, 3, 2, 131)
    assert torch.isfinite(stems).all()
    assert stems[:, :, 0].abs().sum(dim=-1).gt(0).all()
    assert torch.count_nonzero(stems[:, :, 1]) == 0
