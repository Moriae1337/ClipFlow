import pytest

from clipflow.rendering.overlay import build_overlay_filter


def test_ass_preserves_original_timeline():
    graph = build_overlay_filter("ass", start=14)

    assert "settb=" not in graph
    assert "PTS+14.000000000/TB" in graph
    assert "ass=overlay.ass" in graph
    assert "PTS-14.000000000/TB" in graph


def test_png_uses_second_input():
    graph = build_overlay_filter("png")

    assert "[0:v:0][1:v:0]overlay" in graph


def test_resize_after_overlay():
    graph = build_overlay_filter("png", height=540)

    assert graph.endswith(",scale=-2:540[outv]")


@pytest.mark.parametrize("height", [0, -2, 541])
def test_invalid_height(height):
    with pytest.raises(ValueError):
        build_overlay_filter("ass", height=height)


@pytest.mark.parametrize("start", [-1, float("nan"), float("inf")])
def test_invalid_start(start):
    with pytest.raises(ValueError):
        build_overlay_filter("ass", start=start)


def test_unsupported_overlay():
    with pytest.raises(ValueError):
        build_overlay_filter("unknown")
