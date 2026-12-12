"""Select inference devices through each model's own backend."""

import sys
import os
from types import SimpleNamespace

import pytest

from clipflow.dialogue.adapters.whisper import FasterWhisperEngine


@pytest.mark.parametrize("cuda_count,device,precision", [(1, "cuda", "float16"), (0, "cpu", "int8")])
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
    from clipflow.dialogue.adapters import whisper as speech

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
    (RuntimeError("CUDA out of memory. Tried to allocate 1 GiB"), True),
    (RuntimeError("CUDA failed with error out of memory"), True),
    (RuntimeError("CUDA error: no kernel image is available for execution on the device"), True),
    (RuntimeError("CUDA driver version is insufficient for CUDA runtime version"), True),
    (RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"), True),
    (OSError("Could not load cudnn_ops64_9.dll"), True),
    (RuntimeError("Could not locate cudnn_ops64_9.dll. Please make sure it is in your library path!"), True),
    (RuntimeError("invalid audio file"), False),
    (RuntimeError("model weights not found"), False),
    (PermissionError("Permission denied: cublas64_12.dll"), False),
    (RuntimeError("unexpected CUDA result"), False),
    (KeyboardInterrupt(), False),
    (SystemExit(), False),
])
def test_cuda_fallback_only_recognizes_runtime_failures(error, recoverable):
    from clipflow.dialogue.adapters.runtime import is_cuda_runtime_failure

    assert is_cuda_runtime_failure(error) is recoverable


def _whisper_backend(monkeypatch, model):
    from clipflow.dialogue.adapters import whisper as speech

    monkeypatch.setattr(speech, "_configure_cuda_libraries", lambda: None)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model))


@pytest.mark.parametrize("cpu_fails", [False, True])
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


def test_whisper_midstream_cuda_failure_discards_partial_transcript(tmp_path, monkeypatch):
    import weakref
    from clipflow.tracing import trace_run, span

    source = tmp_path / "source.wav"
    source.touch()
    devices, gpu_refs = [], []

    class Model:
        def __init__(self, name, *, device, compute_type):
            self.device = device
            devices.append(device)
            if device == "cuda":
                gpu_refs.append(weakref.ref(self))
            else:
                assert gpu_refs[0]() is None, "GPU model retained during CPU allocation"

        def transcribe(self, path, **kwargs):
            def segments():
                if self.device == "cuda":
                    yield SimpleNamespace(text="partial", start=0, end=1, words=[])
                    raise RuntimeError("CUDA out of memory")
                yield SimpleNamespace(text="complete", start=2, end=3, words=[
                    SimpleNamespace(word=" complete", start=2, end=3, probability=.9),
                ])
            return segments(), SimpleNamespace(language="en", duration=4)

    _whisper_backend(monkeypatch, Model)
    engine = FasterWhisperEngine()
    with trace_run("fallback") as trace, span("recognition"):
        result = engine.extract_speech_timestamps(str(source))
        again = engine.extract_speech_timestamps(str(source))
    assert devices == ["cuda", "cpu"]
    assert [(s.text, s.start, s.end) for s in result.segments] == [("complete", 2, 3)]
    assert result.segments[0].words[0].word == "complete"
    assert again.model_dump() == result.model_dump()
    assert trace.spans[0].attributes["device"] == "cpu"
    assert "out of memory" in trace.spans[0].attributes["fallback_reason"]


@pytest.mark.parametrize("failure", [RuntimeError("invalid audio"), KeyboardInterrupt(), SystemExit()])
def test_whisper_unrelated_failures_never_retry_cpu(tmp_path, monkeypatch, failure):
    devices = []

    class Model:
        def __init__(self, name, *, device, compute_type):
            devices.append(device)

        def transcribe(self, *args, **kwargs):
            raise failure

    source = tmp_path / "source.wav"
    source.touch()
    _whisper_backend(monkeypatch, Model)
    with pytest.raises(type(failure)) as raised:
        FasterWhisperEngine().extract_speech_timestamps(str(source))
    assert raised.value is failure
    assert devices == ["cuda"]


def test_whisper_cpu_inference_failure_does_not_retry_gpu(tmp_path, monkeypatch):
    devices = []

    class Model:
        def __init__(self, name, *, device, compute_type):
            self.device = device
            devices.append(device)

        def transcribe(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory" if self.device == "cuda" else "bad CPU result")

    source = tmp_path / "source.wav"
    source.touch()
    _whisper_backend(monkeypatch, Model)
    with pytest.raises(RuntimeError, match="bad CPU result"):
        FasterWhisperEngine().extract_speech_timestamps(str(source))
    assert devices == ["cuda", "cpu"]


def test_demucs_fallback_retries_only_failed_excerpt_and_stays_on_cpu(tmp_path, monkeypatch, caplog):
    import weakref
    from clipflow.dialogue.adapters.demucs import DemucsDialogueSeparator
    from clipflow.dialogue.models import DialogueOption

    devices, calls, saved, gpu_refs = [], [], [], []

    class Separator:
        samplerate = 44100

        def __init__(self, model, device):
            self.device = device
            devices.append(device)
            if device == "cuda":
                gpu_refs.append(weakref.ref(self))
            else:
                assert gpu_refs[0]() is None, "GPU separator retained during CPU allocation"

        def separate_audio_file(self, path):
            name = os.path.basename(path)
            calls.append((self.device, name))
            if name == "second.wav" and self.device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return None, {"vocals": self.device + name}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, "demucs.api", SimpleNamespace(
        Separator=Separator, save_audio=lambda data, path, samplerate: saved.append(data),
    ))
    options = [DialogueOption(name, "asset", "Hello.", 1, 2, "source.mp4", 10, .9)
               for name in ("first", "second", "third")]
    adapter = DemucsDialogueSeparator(runner=lambda command: None)
    result = adapter.isolate(options, tmp_path)
    assert devices == ["cuda", "cpu"]
    assert calls == [("cuda", "first.wav"), ("cuda", "second.wav"),
                     ("cpu", "second.wav"), ("cpu", "third.wav")]
    assert saved == ["cudafirst.wav", "cpusecond.wav", "cputhird.wav"]
    assert list(result) == ["first", "second", "third"]
    assert [(stem.source_start, stem.source_end) for stem in result.values()] == [(.8, 1.8)] * 3
    adapter.isolate(options[:1], tmp_path)
    assert devices[-1] == "cpu"
    assert "CPU fallback" in caplog.text


@pytest.mark.parametrize("failure,expected", [
    (RuntimeError("CUDA out of memory"), ["cuda", "cpu"]),
    (RuntimeError("missing model weights"), ["cuda"]),
    (KeyboardInterrupt(), ["cuda"]),
])
def test_demucs_initialization_fallback_is_bounded(tmp_path, monkeypatch, failure, expected):
    from clipflow.dialogue.adapters.demucs import DemucsDialogueSeparator
    from clipflow.dialogue.models import DialogueOption

    devices = []

    def separator(model, device):
        devices.append(device)
        raise failure if device == "cuda" else RuntimeError("CPU initialization failed")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, "demucs.api", SimpleNamespace(Separator=separator, save_audio=lambda *args: None))
    with pytest.raises(type(failure)):
        DemucsDialogueSeparator().isolate(
            [DialogueOption("cue", "asset", "Hello.", 1, 2, "source.mp4", 10, .9)], tmp_path,
        )
    assert devices == expected
