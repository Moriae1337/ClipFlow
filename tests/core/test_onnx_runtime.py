from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.core import onnx_runtime
from clipflow.core.onnx_runtime import select_providers
from clipflow.sound.audio import inverse_stft, stft
from clipflow.sound.separation.demucs import _htd_ispec_numpy, _htd_spec_numpy

DML = ("DmlExecutionProvider", {"device_id": 1})


@pytest.fixture
def gpu(monkeypatch, tmp_path):
    """Record session creation and inject failures during inference."""
    import onnxruntime as ort

    calls = []
    failures = []

    class Session:
        def get_providers(self):
            return [DML[0] if calls[-1][0] == DML else "CPUExecutionProvider"]

        def run(self, outputs, inputs):
            if failures:
                raise RuntimeError(failures.pop(0))
            return []

    def open_session(path, providers, sizes, threads, lean):
        calls.append((providers[0], lean))
        return Session()

    monkeypatch.setattr(onnx_runtime, "windows_cards", lambda: [(1, 4 * 2**30, 0)])
    monkeypatch.setattr(onnx_runtime, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(onnx_runtime, "_open", open_session)
    return onnx_runtime.OnnxModel(tmp_path / "test.onnx", device="gpu"), calls, failures


def test_memory_pressure_retries_then_remembers_cpu_for_that_size(gpu):
    model, calls, failures = gpu
    failures.extend(["0x8007000E", "out of memory"])
    model.run({}, {"width": 1024})
    model.run({}, {"width": 256})
    model.run({}, {"width": 1024})
    assert calls == [
        (DML, False),
        (DML, True),
        ("CPUExecutionProvider", False),
        (DML, False),
        ("CPUExecutionProvider", False),
    ]


def test_a_computer_without_free_memory_gets_a_plain_answer(gpu):
    model, calls, failures = gpu
    failures.extend(["bad allocation"] * 3)
    with pytest.raises(RuntimeError, match="Not enough free memory to run test.onnx"):
        model.run({})
    assert [call[0] for call in calls] == [DML, DML, "CPUExecutionProvider"]


@pytest.mark.parametrize(
    "platform, device, available, expected",
    [
        ("win32", "auto", ["Dml"], [("DmlExecutionProvider", {"device_id": 1})]),
        ("win32", "2", ["Dml", "CUDA"], [
            ("DmlExecutionProvider", {"device_id": 2}), ("CUDAExecutionProvider", {"device_id": 2}),
        ]),
        ("win32", "cpu", ["Dml", "CUDA"], []),
        ("darwin", "auto", ["CoreML"], []),
        ("darwin", "gpu", ["CoreML"], ["CoreMLExecutionProvider"]),
        ("linux", "auto", ["ROCM", "CUDA"], ["CUDAExecutionProvider", "ROCMExecutionProvider"]),
        ("linux", "0", ["OpenVINO", "ROCM", "CUDA"], [
            ("CUDAExecutionProvider", {"device_id": 0}), ("ROCMExecutionProvider", {"device_id": 0}),
            "OpenVINOExecutionProvider",
        ]),
    ],
)
def test_select_providers(
    monkeypatch: pytest.MonkeyPatch, platform: str, device: str, available: list[str], expected: list
) -> None:
    monkeypatch.setattr(onnx_runtime, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(onnx_runtime, "windows_cards", lambda: [(0, 0, 16), (1, 8, 0)])
    names = [f"{name}ExecutionProvider" for name in available]
    assert select_providers([*names, "CPUExecutionProvider"], device=device) == [*expected, "CPUExecutionProvider"]


def test_bandit_numpy_stft_istft_roundtrip():
    rng = np.random.default_rng(123)
    wave = (rng.standard_normal((2, 264600)).astype(np.float32) * 0.1)
    spec = stft(wave, 2048, 512, pad_mode="constant", normalization="window")
    assert spec.shape == (2, 1025, 517)
    rebuilt = inverse_stft(spec, 2048, 512, wave.shape[-1], normalization="window")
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
