from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.editing.retiming import motion_report
from clipflow.picture.rendering.enhance import interpolation
from clipflow.picture.rendering.enhance.interpolation import InterpolationSession
from clipflow.picture.rendering.frame_decoder import DecodedFrame


def sample(timestamp, value):
    image = np.full((180, 320, 3), value, np.uint8)
    return DecodedFrame(timestamp, SimpleNamespace(to_ndarray=lambda format: image))


@pytest.mark.parametrize(
    "mode,target,start,end,value,reason",
    [
        ("off", 0.45, 0, 2, 20, "original"),
        ("auto", 0, 0, 2, 255, "original"),
        ("auto", 0.99, 0, 2, 255, "cut"),
        ("auto", 0.5, 0.1, 2, 20, "boundary"),
        ("auto", 0.5, 0, 2, 0, "repeat"),
        ("auto", 0.08, 0, 2, 20, "native"),
    ],
)
def test_protected_frames_never_load_weights(
    monkeypatch: pytest.MonkeyPatch, mode: str, target: float, start: float, end: float, value: int, reason: str
) -> None:
    monkeypatch.setattr(interpolation, "_load", lambda name: pytest.fail(name))
    left = sample(0, 0)
    session = InterpolationSession()
    actual = session.select(mode, left, sample(1, value), target, start, end)
    assert actual is left
    assert session.counts == {reason: 1}


def test_installed_rife_on_cpu():
    path = interpolation.weights_file("rife")
    if not path.is_file():
        pytest.skip("Local VFI weights unavailable")
    torch = pytest.importorskip("torch")
    from clipflow.picture.rendering.enhance.models_torch import Rife

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        net = Rife(path, "cpu")
        a = np.zeros((90, 160, 3), np.uint8)
        a[20:60, 20:50] = (0, 128, 255)
        b = np.roll(a, 8, axis=1)
        out = net.interpolate(a, b, 0.5)
        assert out.shape == a.shape and out.dtype == a.dtype
        assert np.any(a != out) and np.any(b != out)
        assert out[:, :, 2].mean() > out[:, :, 0].mean()
        grid = net._grid
        assert np.array_equal(out, net.interpolate(a, b, 0.5))
        assert net._grid is grid
        assert net.interpolate(a[:64], b[:64], 0.5).shape == a[:64].shape
        assert net._grid is not grid
        assert np.array_equal(out, net.interpolate(a, b, 0.5))
    finally:
        torch.set_num_threads(previous)


def pair():
    a = np.zeros((180, 320, 3), np.uint8)
    a[50:130, 20:60] = 200
    b = np.roll(a, 80, axis=1)
    return [
        DecodedFrame(i, SimpleNamespace(to_ndarray=lambda format, f=f: f))
        for i, f in enumerate((a, b))
    ]


def _observe(left, right, interpolate, *, frame, mode="auto"):
    """Return the chosen picture and the session that counted it."""
    session = interpolation.InterpolationSession()
    session.rife_available = True
    session.models["rife"] = SimpleNamespace(interpolate=interpolate)
    session.begin_clip(0, frame)
    return session.observe(session.select(mode, left, right, 0.5, 0, 2)), session


@pytest.mark.parametrize("mode", ["auto", "rife"])
def test_report_on_preview_clock(mode):
    pytest.importorskip("av")
    left, right = pair()
    plan = SimpleNamespace(timeline_start=10, clips=[SimpleNamespace(time_map=True, timeline_start=11)])
    result, session = _observe(left, right, lambda a, b, alpha: np.roll(a, 180, axis=1), frame=30, mode=mode)
    report = motion_report(plan, session)
    assert (result is left) == (mode == "auto")
    assert report["mapped_decisions"]["inference_calls"] == 1
    assert report["mapped_decisions"].get("quality_hold", 0) == int(mode == "auto")
    assert report["motion_review"][0]["samples"][0]["preview_seconds"] == 1


@pytest.mark.parametrize("mode", ["film"])
def test_rounded_in_point_keeps_first_picture_instead_of_previous_scene(mode):
    before = DecodedFrame(6.7, None)
    kept = DecodedFrame(6.733333333, None)
    session = interpolation.InterpolationSession()
    assert session.select(mode, before, kept, 6.733333, 6.733333, 7) is kept
    assert session.select(mode, before, kept, 6.733333, 6.733333, kept.timestamp) is before
