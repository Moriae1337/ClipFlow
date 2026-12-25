"""Check source-relative separation without model downloads."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.core.workspace import Workspace
from clipflow.sound import source_effects as effects


@pytest.fixture
def excerpt(tmp_path, monkeypatch):
    (tmp_path / "input.wav").touch()
    audio = np.zeros((441, 2), dtype=np.float32)
    audio[100, 0], audio[120, 1] = 0.5, -0.25
    calls = []

    def decode(path, rate, start, duration):
        calls.append("decode")
        assert (rate, start) == (44100, 1.5)
        assert duration == pytest.approx(0.01)
        return audio.copy()

    def bandit(x):
        calls.append("bandit")
        return dict(speech=x * 2, music=x / 2, effects=x / 4)

    def demucs(x):
        calls.append("demucs")
        return x * 3

    monkeypatch.setattr(effects, "read_audio", decode)
    monkeypatch.setattr("clipflow.sound.bandit.BanditEffectsSeparator", lambda: SimpleNamespace(stems=bandit))
    monkeypatch.setattr("clipflow.source.dialogue.demucs.DemucsDialogueSeparator", lambda: SimpleNamespace(vocals=demucs))
    return Workspace(tmp_path), audio, calls


@pytest.mark.parametrize("mode", ["demucs"])
def test_separation_modes(excerpt, mode):
    pytest.importorskip("mcp")
    import anyio

    from tests.helpers.operations_server import create_server

    workspace, audio, calls = excerpt

    async def run():
        server = create_server(SimpleNamespace(workspace=workspace))
        args = dict(path="input.wav", start=1.5, end=1.51)
        if mode:
            args["model"] = mode
        result = await server.call_tool("separate_audio", args)
        return result[1] if isinstance(result, tuple) else json.loads(result[0].text)

    report = anyio.run(run)
    expected = {"original": 1}
    models = ["decode"]
    if mode != "demucs":
        models.append("bandit")
        expected.update(speech=2, music=0.5, effects=0.25)
    if mode in ("demucs", "both"):
        models.append("demucs")
        expected["demucs_vocals"] = 3
    assert calls == models
    assert report["stem_origin"] == 1.5
    assert report["samples"] == len(audio)
    assert report["stems"].keys() == expected.keys()
    for name, scale in expected.items():
        samples, rate = sf.read(workspace.root / report["stems"][name])
        assert rate == report["sample_rate"] == 44100
        np.testing.assert_array_equal(samples, audio * scale)


def test_demucs_cached_tensor_preserves_input(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    api = pytest.importorskip("demucs.api")
    hf = pytest.importorskip("demucs.hf")
    hub = pytest.importorskip("huggingface_hub")
    from clipflow.source.dialogue.demucs import DemucsDialogueSeparator

    audio = np.arange(12, dtype=np.float32).reshape(6, 2)
    original = audio.copy()
    manifest = tmp_path / "htdemucs.yaml"
    manifest.write_text("models: [fixture]", encoding="utf-8")
    files = []

    def cached(repo, filename, *, local_files_only):
        assert local_files_only
        files.append(filename)
        return str(tmp_path / filename)

    def separate(self, waveform, sr):
        assert sr == 44100
        assert waveform.dtype == torch.float32
        np.testing.assert_array_equal(waveform.numpy(), original.T)
        return waveform, {"vocals": waveform.mul_(2)}

    model = SimpleNamespace(audio_channels=2, samplerate=44100)
    monkeypatch.setattr(hub, "hf_hub_download", cached)
    monkeypatch.setattr(hf, "load_safetensors_model", lambda path: model)
    monkeypatch.setattr(hf, "BagOfModels", lambda models, *_: SimpleNamespace(eval=lambda: models[0]))
    monkeypatch.setattr(api.Separator, "separate_tensor", separate)
    result = DemucsDialogueSeparator().vocals(audio)
    assert files == ["htdemucs.yaml", "fixture.safetensors"]
    np.testing.assert_array_equal(audio, original)
    np.testing.assert_array_equal(result, original * 2)
