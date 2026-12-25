from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.picture.rendering.enhance import interpolation
from clipflow.picture.rendering.enhance.interpolation import InterpolationSession, interpolation_report
from clipflow.picture.rendering.frame_decoder import DecodedFrame


def sample(timestamp, value):
    image = np.full((180, 320, 3), value, np.uint8)
    return DecodedFrame(timestamp, SimpleNamespace(to_ndarray=lambda format: image))


@pytest.mark.parametrize(
    "target,start,end,value,reason",
    [
        (0.5, 0.1, 2, 20, "boundary"),
        (0.5, 0, 2, 0, "repeat"),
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


def test_missing_weights_report_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="CLIPFLOW_VFI_DIR"):
        InterpolationSession().select("rife", sample(0, 0), sample(1, 20), 0.5, 0, 2)


def test_film_bisection_grid_and_depth():
    pytest.importorskip("torch")
    from clipflow.picture.rendering.enhance.interpolation_models import Film

    for i in range(101):
        calls = []
        fake = SimpleNamespace(predict=lambda a, b, log=calls: log.append(1) or (a + b) / 2)
        assert Film.interpolate(fake, 0, 1, i / 100) == round(i / 100 * 8) / 8
        assert len(calls) <= 3


@pytest.mark.parametrize("name", ["rife"])
def test_installed_model_on_cpu(name):
    if not interpolation.weights_file(name).is_file():
        pytest.skip("Local VFI weights unavailable")
    torch = pytest.importorskip("torch")
    from clipflow.picture.rendering.enhance.interpolation_models import Film, Rife

    cls = Film if name == "film" else Rife
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        net = cls(interpolation.weights_file(name), "cpu")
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
    from clipflow.picture.rendering.enhance.interpolation_models import Film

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
