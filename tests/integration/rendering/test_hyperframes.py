"""Validate small synthetic graphics exports on their presentation clock."""

import shutil
import subprocess
from fractions import Fraction

import pytest

from clipflow.rendering.hyperframes import validate_graphics_render

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Needs FFmpeg and FFprobe"
)


def _movie(tmp_path, *, fps=30, count=4, alpha=0.5, prores=False, audio=False, gap=False):
    """Write a tiny MOV, optionally delaying frames from index two onward."""
    movie = tmp_path / "title.mov"
    source = f"color=red@{alpha}:s=64x36:r={fps},format=argb"
    args = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i", source]
    if audio:
        args += ["-f", "lavfi", "-i", "anullsrc=r=8000:d=0.1", "-c:a", "pcm_s16le"]
    if gap:
        args += ["-vf", "setpts='N+gte(N,2)'", "-fps_mode", "passthrough"]
    if prores:
        args += ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"]
    else:
        args += ["-c:v", "qtrle", "-pix_fmt", "argb"]
    subprocess.run([*args, "-frames:v", str(count), str(movie)], check=True, timeout=30)
    return movie


def test_lossless_fractional_clock(tmp_path):
    fps = Fraction(30000, 1001)
    movie = _movie(tmp_path, fps=fps)
    report = validate_graphics_render(movie, width=64, height=36, fps=fps, duration_frames=4)
    assert report["timing_verified"] and report["fps"] == "30000/1001"
    assert report["sampled_transparency"] and report["alpha_samples"] == [127] * 4
    assert (report["codec"], report["pixel_format"]) == ("qtrle", "argb")


def test_prores_single_frame_checks_end_time(tmp_path):
    movie = _movie(tmp_path, count=1, prores=True)
    args = dict(width=64, height=36, duration_frames=1, profile="prores")
    report = validate_graphics_render(movie, fps=Fraction(30), **args)
    assert report["codec"] == "prores" and report["sampled_transparency"]
    with pytest.raises(ValueError, match="duration"):
        validate_graphics_render(movie, fps=Fraction(60), **args)


def test_opaque_graphics_need_explicit_permission(tmp_path):
    movie = _movie(tmp_path, alpha=1)
    args = dict(width=64, height=36, fps=Fraction(30), duration_frames=4)
    with pytest.raises(ValueError, match="No transparency"):
        validate_graphics_render(movie, **args)
    report = validate_graphics_render(movie, **args, require_transparency=False)
    assert not report["sampled_transparency"]


def test_reject_mismatched_graphics_request(tmp_path):
    movie = _movie(tmp_path)
    args = dict(width=64, height=36, fps=Fraction(30), duration_frames=4)
    for change, message in [
        ({"width": 80}, "Expected 80x36"),
        ({"duration_frames": 5}, "Expected 5 frames, got 4"),
        ({"fps": Fraction(24)}, "timing at frame 1"),
        ({"profile": "prores"}, "Expected ProRes"),
    ]:
        with pytest.raises(ValueError, match=message):
            validate_graphics_render(movie, **{**args, **change})


@pytest.mark.parametrize(
    "change, message", [({"gap": True}, "timing at frame 2"), ({"audio": True}, "silent")]
)
def test_reject_gap_or_audio(tmp_path, change, message):
    movie = _movie(tmp_path, **change)
    with pytest.raises(ValueError, match=message):
        validate_graphics_render(movie, width=64, height=36, fps=Fraction(30), duration_frames=4)
