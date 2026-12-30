"""Select inference devices through each model's own backend."""

import os
import sys
from types import SimpleNamespace

import pytest

from clipflow.source.dialogue.whisper import FasterWhisperEngine


@pytest.mark.parametrize("cuda_count,device,precision", [(0, "cpu", "int8"), (1, "cuda", "float16")])
def test_whisper_uses_ctranslate2_device_even_when_torch_disagrees(
    monkeypatch, cuda_count, device, precision,
):
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        get_cuda_device_count=lambda: cuda_count,
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: not bool(cuda_count)),
    ))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(
        WhisperModel=lambda model, **settings: SimpleNamespace(model=model, **settings),
    ))

    engine = FasterWhisperEngine()
    engine.lazy_load()

    assert engine._model.device == device
    assert engine._model.compute_type == precision


@pytest.mark.skipif(os.name != "nt", reason="Windows DLL search path")
@pytest.mark.parametrize("bundled_cuda", [True, False])
def test_whisper_exposes_bundled_cuda12_dlls_without_duplicate_search_paths(
    tmp_path, monkeypatch, bundled_cuda,
):
    from clipflow.source.dialogue import whisper as speech

    library_dir = tmp_path / "torch" / "lib"
    library_dir.mkdir(parents=True)
    if bundled_cuda:
        (library_dir / "cublas64_12.dll").touch()
    monkeypatch.setattr(speech, "distribution", lambda name: SimpleNamespace(
        locate_file=lambda relative: library_dir,
    ), raising=False)
    monkeypatch.setenv("PATH", "original-search-path")

    speech._configure_cuda_libraries()
    speech._configure_cuda_libraries()

    expected = [str(library_dir), "original-search-path"] if bundled_cuda else ["original-search-path"]
    assert os.environ["PATH"].split(os.pathsep) == expected


@pytest.mark.parametrize("error,recoverable", [
    (SystemExit(), False),
    (RuntimeError("CUDA out of memory"), True),
    (PermissionError("CUDA out of memory"), False),
    (RuntimeError("invalid audio"), False),
])
def test_cuda_fallback_only_recognizes_runtime_failures(error, recoverable):
    from clipflow.core.hardware import is_cuda_runtime_failure

    assert is_cuda_runtime_failure(error) is recoverable


def _whisper_backend(monkeypatch, model):
    from clipflow.source.dialogue import whisper as speech

    monkeypatch.setattr(speech, "_configure_cuda_libraries", lambda: None)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model))


@pytest.mark.parametrize("cpu_fails", [True, False])
def test_whisper_cuda_initialization_retries_cpu_once(monkeypatch, cpu_fails, caplog):
    devices = []

    def model(name, *, device, compute_type):
        devices.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
        if cpu_fails:
            raise RuntimeError("CPU initialization failed")
        return SimpleNamespace(device=device)

    _whisper_backend(monkeypatch, model)
    engine = FasterWhisperEngine()
    engine.lazy_load()
    engine.lazy_load()
    assert devices == [("cuda", "float16"), ("cpu", "int8")]
    assert (engine._model is None) is cpu_fails
    assert "CPU fallback" in caplog.text


def _failing_whisper(tmp_path, monkeypatch, errors):
    devices = []

    class Model:
        def __init__(self, name, *, device, compute_type):
            self.device = device
            devices.append(device)

        def transcribe(self, *args, **kwargs):
            raise errors[self.device]

    source = tmp_path / "source.wav"
    source.touch()
    _whisper_backend(monkeypatch, Model)
    return str(source), devices


@pytest.mark.parametrize("failure", [RuntimeError("invalid audio"), SystemExit()])
def test_whisper_unrelated_failures_never_retry_cpu(tmp_path, monkeypatch, failure):
    source, devices = _failing_whisper(tmp_path, monkeypatch, {"cuda": failure})
    with pytest.raises(type(failure)) as raised:
        FasterWhisperEngine().extract_speech_timestamps(source)
    assert raised.value is failure
    assert devices == ["cuda"]


def test_whisper_cpu_inference_failure_does_not_retry_gpu(tmp_path, monkeypatch):
    source, devices = _failing_whisper(tmp_path, monkeypatch, {
        "cuda": RuntimeError("CUDA out of memory"),
        "cpu": RuntimeError("bad CPU result"),
    })
    with pytest.raises(RuntimeError, match="bad CPU result"):
        FasterWhisperEngine().extract_speech_timestamps(source)
    assert devices == ["cuda", "cpu"]
