"""Exercise alpha-layer checks independently of the compositor."""

import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from clipflow.rendering.layer_compatibility import LayerMedia, check_layer, probe_layer_media


BASE = LayerMedia(Path("video.mp4"), (160, 90), "h264", "yuv420p", True,
                  Fraction(1, 1000), tuple(range(0, 1000, 100)), 1000)
LAYER = replace(BASE, path=Path("letters.mov"), codec="qtrle", pixel_format="argb", has_audio=False)


@pytest.mark.parametrize("scale,offset", [(1, 0), (2, 0), (1, 20), (1, -20)])
def test_interior_frame_shift_at_equal_mean_rate(scale, offset):
    ticks = [p * scale for p in BASE.pts]
    ticks[4] += offset
    layer = replace(LAYER, tick=BASE.tick / scale, pts=tuple(ticks), end=BASE.end * scale)
    report = check_layer(BASE, layer)
    assert report["compatible"] == report["timestamps_match"] == (offset == 0)
    if offset:
        assert report["problems"] == [f"frame 4: expected 0.400000000 s, got {0.4 + offset / 1000:.9f} s"]


@pytest.mark.parametrize("change,reason", [
    ({"has_audio": True}, "audio"),
    ({"pixel_format": "rgb24"}, "qtrle/argb"),
    ({"codec": "png"}, "qtrle/argb"),
    ({"path": Path("other.mkv")}, ".mov"),
    ({"size": (90, 160)}, "resolution"),
    ({"pts": BASE.pts[:-1]}, "frame count"),
    ({"pts": (1, *BASE.pts[1:])}, "frame 0"),
    ({"end": 1001}, "end:"),
])
def test_incompatible_layer(change, reason):
    report = check_layer(BASE, replace(LAYER, **change))
    assert not report["compatible"] and reason in report["problems"][0]


def test_quantization_and_missing_evidence():
    coarse = replace(LAYER, tick=Fraction(1, 333), pts=tuple(round(p * 333 / 1000) for p in BASE.pts), end=333)
    assert check_layer(BASE, coarse)["compatible"]
    assert check_layer(BASE, replace(LAYER, pixel_format="rgb24"))["has_alpha"] is False
    for pts in [(), (1, 1), (20, 10), (0, 1000)]:
        with pytest.raises(ValueError, match="letters.mov"):
            replace(LAYER, pts=pts)


def test_probe_decodes_base_and_silent_mov(tmp_path):
    source, layer = tmp_path / "clip.mp4", tmp_path / "agent's [layer].mov"
    inputs = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "lavfi", "-i"]
    subprocess.run([*inputs, "color=blue:s=160x90:r=10:d=1", "-f", "lavfi", "-i",
                    "sine=duration=1", "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)
    subprocess.run([*inputs, "color=red@0.5:s=160x90:r=10:d=1,format=argb",
                    "-c:v", "qtrle", str(layer)], check=True)
    base, overlay = probe_layer_media(source), probe_layer_media(layer)
    assert base.has_audio and len(base.pts) == 10
    assert check_layer(base, overlay) == {
        "layer": str(layer), "compatible": True, "resolution_match": True,
        "timestamps_match": True, "has_alpha": True, "has_audio": False, "problems": [],
    }
