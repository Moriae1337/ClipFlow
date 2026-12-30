"""Check ONNX Runtime selection, its fallbacks and the numpy steps around the exported models."""

import numpy as np
import pytest

from clipflow.core import onnx_runtime
from clipflow.core.onnx_runtime import default_cpu_threads, select_providers
from clipflow.picture.rendering.enhance.onnx_picture import spans
from clipflow.picture.segmentation.sam2_backend import onnx_folder
from clipflow.picture.segmentation.sam2_onnx import CONSTANTS, GRAPHS
from clipflow.setup.exported import exported
from clipflow.sound import bandit
from clipflow.sound.bandit import _istft_numpy, _stft_numpy
from clipflow.sound.sfx.indexing.clap_audio import features
from clipflow.source.dialogue.demucs import _htd_ispec_numpy, _htd_spec_numpy


def test_bandit_uses_onnx_when_only_torch_is_installed(tmp_path, monkeypatch):
    separator = bandit.BanditEffectsSeparator(tmp_path)
    separator.onnx_file.touch()
    monkeypatch.setattr(bandit, "find_spec", lambda name: None)
    monkeypatch.setattr(bandit, "prefer_pytorch", lambda *args, **kwargs: True)
    monkeypatch.setattr(separator, "_separate_onnx", lambda audio, names: {"effects": audio})
    audio = np.zeros((2, 128), dtype=np.float32)
    assert separator.stems(audio)["effects"] is audio


def test_select_providers_windows_prefers_dml_discrete_gpu():
    got = select_providers(
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        platform="win32",
        device="auto",
        dml_device_id=1,
    )
    assert got == [("DmlExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"]


def test_select_providers_windows_explicit_device_id():
    got = select_providers(
        ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        platform="win32",
        device="2",
    )
    assert got == [
        ("DmlExecutionProvider", {"device_id": 2}),
        ("CUDAExecutionProvider", {"device_id": 2}),
        "CPUExecutionProvider",
    ]


def test_select_providers_macos_uses_coreml_only_on_request():
    available = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert select_providers(available, platform="darwin", device="auto") == ["CPUExecutionProvider"]
    assert select_providers(available, platform="darwin", device="gpu")[0] == "CoreMLExecutionProvider"


def test_select_providers_linux_prefers_cuda_then_rocm_then_cpu():
    got = select_providers(
        ["CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"],
        platform="linux",
        device="auto",
    )
    assert got == ["CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]


def test_select_providers_cpu_override():
    got = select_providers(
        ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        platform="win32",
        device="cpu",
    )
    assert got == ["CPUExecutionProvider"]


@pytest.mark.parametrize("cards, first", [([(0, 0, 8)], ("DmlExecutionProvider", {"device_id": 0})),
                                          ([], "CPUExecutionProvider")])
def test_hidden_nvidia_card_is_not_used(monkeypatch, cards, first):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(onnx_runtime, "windows_cards", lambda: cards)
    available = ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert select_providers(available, platform="win32", device="auto")[0] == first


def test_default_cpu_threads_respects_env(monkeypatch):
    monkeypatch.setenv("CLIPFLOW_ORT_THREADS", "6")
    assert default_cpu_threads() == 6


def test_bandit_numpy_stft_istft_roundtrip():
    rng = np.random.default_rng(123)
    wave = (rng.standard_normal((2, 264600)).astype(np.float32) * 0.1)
    spec = _stft_numpy(wave, n_fft=2048, hop=512)
    assert spec.shape == (2, 1025, 517)
    rebuilt = _istft_numpy(spec, length=wave.shape[-1], n_fft=2048, hop=512)
    err = float(np.max(np.abs(rebuilt - wave)))
    assert err < 1e-5


def test_htdemucs_numpy_stft_istft_roundtrip():
    rng = np.random.default_rng(456)
    seg_len = int(7.8 * 44100)
    wave = (rng.standard_normal((2, seg_len)).astype(np.float32) * 0.1)
    spec = _htd_spec_numpy(wave)
    assert spec.shape == (2, 2048, 336)
    rebuilt = _htd_ispec_numpy(spec[None], length=seg_len)[0]
    # Interior samples round-trip accurately (outer Nyquist bin zeroed in HTDemucs).
    interior_err = float(np.sqrt(np.mean((rebuilt[:, 4096:-4096] - wave[:, 4096:-4096]) ** 2)))
    assert interior_err < 1e-2


def test_sam_export_counts_only_when_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path))
    folder = tmp_path / "onnx_tiny_1024"
    folder.mkdir()
    names = [*(f"{graph}.onnx" for graph in GRAPHS), CONSTANTS]
    for name in names:
        assert onnx_folder("balanced") is None and not exported("sam")
        (folder / name).write_bytes(b"ok")
    assert onnx_folder("balanced") == folder
    assert len(exported("sam")) == len(names)
    assert onnx_folder("fast") is None


def test_spans_cover_a_side_once_and_keep_margins(subtests):
    for length in [100, 368, 369, 640, 1080, 1920]:
        with subtests.test(length=length):
            tiles = spans(length, 368, 24)
            assert tiles[0][1] == 0 and tiles[-1][2] == length
            assert all(a[2] == b[1] for a, b in zip(tiles, tiles[1:]))
            for start, first, last in tiles:
                assert start >= 0 and (length <= 368 or start + 368 <= length)
                assert first == 0 or first - start >= 24
                assert last == length or start + 368 - last >= 24


def test_model_steps_down_to_the_processor(monkeypatch, tmp_path):
    class Session:
        def __init__(self, providers):
            self.providers = [p if isinstance(p, str) else p[0] for p in providers]

        def get_providers(self):
            return self.providers

        def run(self, names, inputs):
            if self.providers[0] != "CPUExecutionProvider":
                raise RuntimeError("887A0006 the device hung")
            return [inputs["x"] + 1]

    def fake_open(path, providers, *rest):
        return Session(providers)

    monkeypatch.setattr(onnx_runtime, "_open", fake_open)
    monkeypatch.setattr(onnx_runtime, "select_providers", lambda available, device=None, **_: (
        ["CPUExecutionProvider"] if device == "cpu" else ["DmlExecutionProvider", "CPUExecutionProvider"]))
    model = onnx_runtime.OnnxModel(tmp_path / "model.onnx")
    result = model.run({"x": np.zeros(2, np.float32)})[0]
    np.testing.assert_array_equal(result, [1, 1])
    assert model.provider == "CPUExecutionProvider"


def test_clap_picture_repeats_short_sounds_and_rejects_long_ones():
    tone = np.sin(np.arange(48000) * 2 * np.pi * 1000 / 48000).astype(np.float32)
    picture = features(tone)
    assert picture.shape == (1, 1, 1001, 64)
    np.testing.assert_allclose(picture, features(np.tile(tone, 10)), atol=1e-4)
    with pytest.raises(ValueError, match="10 seconds"):
        features(np.zeros(480001, np.float32))
