import sys
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.rendering import interpolation
from clipflow.rendering.frame_decoder import DecodedFrame
from clipflow.rendering.interpolation import InterpolationSession, interpolation_report
from clipflow.rendering.interpolation_policy import choose_backend


def sample(timestamp, value):
    image = np.full((180, 320, 3), value, np.uint8)
    return DecodedFrame(timestamp, SimpleNamespace(to_ndarray=lambda format: image))


@pytest.mark.parametrize(
    "target,start,end,value,reason",
    [
        (0, 0, 2, 20, "original"),
        (0.5, 0, 1, 20, "boundary"),
        (0.5, 0.1, 2, 20, "boundary"),
        (0.5, 0, 2, 0, "repeat"),
        (0.5, 0, 2, 255, "cut"),
        (0.08, 0, 2, 20, "native"),
    ],
)
def test_protected_frames_never_load_weights(monkeypatch, target, start, end, value, reason):
    monkeypatch.setattr(interpolation, "_load", lambda name: pytest.fail(name))
    left = sample(0, 0)
    with interpolation_report() as counts:
        actual = InterpolationSession().select("auto", left, sample(1, value), target, start, end)
    assert actual is left
    assert counts == {reason: 1}


def test_optional_backend_selection():
    assert choose_backend("auto", 0.5) == "rife"
    assert choose_backend("auto", 0.5, rife_available=False) == "film"
    assert choose_backend("film", 0.4) == "film"
    assert choose_backend("rife", 0.02) == "rife"


def test_missing_weights_report_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="CLIPFLOW_VFI_DIR"):
        InterpolationSession().select("rife", sample(0, 0), sample(1, 20), 0.5, 0, 2)


def test_exact_fraction_and_model_reuse(monkeypatch):
    pytest.importorskip("av")
    calls = []

    def load(name):
        calls.append(name)
        return SimpleNamespace(interpolate=lambda a, b, t: calls.append(t) or b)

    monkeypatch.setattr(interpolation, "_load", load)
    with interpolation_report() as report:
        session = InterpolationSession()
        for t in (0.25, 0.73):
            frame = session.select("rife", sample(0, 0), sample(1, 30), t, 0, 2)
            assert frame.timestamp == t
            assert frame.frame.to_ndarray(format="bgr24").mean() == 30
    assert calls == ["rife", 0.25, 0.73]
    assert report == {"rife": 2, "inference_calls": 2}


def test_film_bisection_grid_and_depth():
    pytest.importorskip("torch")
    from clipflow.rendering.interpolation_models import Film

    for i in range(101):
        calls = []
        fake = SimpleNamespace(predict=lambda a, b, log=calls: log.append(1) or (a + b) / 2)
        assert Film.interpolate(fake, 0, 1, i / 100) == round(i / 100 * 8) / 8
        assert len(calls) <= 3


def test_disabled_mode_needs_no_optional_packages(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "av", None)
    left = sample(0, 10)
    assert InterpolationSession().select("off", left, sample(1, 20), 0.3, 0, 2) is left


@pytest.mark.parametrize("name", ["rife", "film"])
def test_installed_model_on_cpu(name):
    if not interpolation._weights(name).is_file():
        pytest.skip("Local VFI weights unavailable")
    torch = pytest.importorskip("torch")
    from clipflow.rendering.interpolation_models import Film, Rife

    cls = Film if name == "film" else Rife
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        net = cls(interpolation._weights(name), "cpu")
        a = np.zeros((90, 160, 3), np.uint8)
        a[20:60, 20:50] = (0, 128, 255)
        b = np.roll(a, 8, axis=1)
        out = net.interpolate(a, b, 0.5)
        assert out.shape == a.shape and out.dtype == a.dtype
        assert np.any(a != out) and np.any(b != out)
        assert out[:, :, 2].mean() > out[:, :, 0].mean()
        if name == "rife":
            grid = net._grid
            assert np.array_equal(out, net.interpolate(a, b, 0.5))
            assert net._grid is grid
            assert net.interpolate(a[:64], b[:64], 0.5).shape == a[:64].shape
            assert net._grid is not grid
            assert np.array_equal(out, net.interpolate(a, b, 0.5))
    finally:
        torch.set_num_threads(previous)


def test_film_session_reuses_only_internal_nodes_of_current_pair():
    pytest.importorskip("av")
    pytest.importorskip("torch")
    from clipflow.rendering.interpolation_models import Film

    model = Film.__new__(Film)
    calls = []
    model.predict = lambda a, b: calls.append(1) or (a + b) // 2
    left, right = sample(0, 0), sample(1, 32)
    with interpolation_report() as report:
        session = InterpolationSession()
        session.models["film"] = model
        for i in range(1, 8):
            result = session.select("film", left, right, i / 8, 0, 2)
            assert np.all(result.frame.to_ndarray(format="bgr24") == i * 4)
        assert len(session.midpoints) == 3
        assert len(calls) == report["inference_calls"] == 7
        other = sample(1, 24)
        result = session.select("film", left, other, 0.5, 0, 2)
        assert result.frame.to_ndarray(format="bgr24").mean() == 12
        session.begin_clip(1, 30)
        assert not session.midpoints
        session.select("film", left, other, 0.5, 0, 2)
        assert len(calls) == report["inference_calls"] == 9
