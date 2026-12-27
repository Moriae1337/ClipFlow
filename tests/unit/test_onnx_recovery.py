"""Check GPU failure recovery without exhausting the host's video memory."""

import pytest

from clipflow.core import onnx_runtime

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

    def open_session(path, providers, sizes, level, threads, lean):
        calls.append((providers[0], lean))
        return Session()

    select = onnx_runtime.select_providers

    def windows_providers(available, *, device):
        return select(available, platform="win32", device=device, dml_device_id=1)

    monkeypatch.setattr(onnx_runtime, "windows_cards", lambda: [(1, 4 * 2**30, 0)])
    monkeypatch.setattr(onnx_runtime, "select_providers", windows_providers)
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


def test_device_loss_disables_gpu_for_all_sizes(gpu):
    model, calls, failures = gpu
    failures.append("0x887A0005")
    model.run({}, {"width": 512})
    model.run({}, {"width": 256})
    assert calls == [(DML, False), ("CPUExecutionProvider", False), ("CPUExecutionProvider", False)]


def test_unrelated_failures_are_not_retried(gpu):
    model, calls, failures = gpu
    failures.append("invalid shape")
    with pytest.raises(RuntimeError, match="invalid shape"):
        model.run({})
    assert len(calls) == 1
