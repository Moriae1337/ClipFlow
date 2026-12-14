"""Verify source selection, holds, dialogue and staged output with real media."""

import subprocess

import pytest
from tests.integration.rendering import test_mapped_renderer as fixtures

from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.contracts.time_map import TimeKeyframe, TimeMap
from clipflow.rendering.renderer import render_preview

media = fixtures.media


def pair(media, **changes):
    video, music, _ = media
    first = TimelineClip(
        asset_path=video, source_start=0.25, source_end=0.75, timeline_start=1, timeline_end=1.5
    )
    second = TimelineClip(
        asset_path=video, source_start=1, source_end=1.5, timeline_start=1.5, timeline_end=2
    )
    stack = {"effects": [{"kind": "opacity", "value": 0.5}]}
    recipe = {
        "after_clip": 0,
        "duration_frames": 4,
        "mode": "over",
        "shortage": "hold",
        "incoming": stack,
        **changes,
    }
    return EditPlan(
        music_path=music,
        music_start=1,
        music_end=2,
        clips=[first, second],
        transition_fps=20,
        transitions=[recipe],
    )


def test_held_edges_and_voice_mix(media, tmp_path):
    edit = pair(media)
    edit.dialogue_overlays = [fixtures.line(media[2], 1.1)]
    dest = tmp_path / "mix.mp4"
    render_preview(edit, str(dest), 160, 90, 20)
    fixtures.assert_video(dest, [*range(5, 13), 16.5, 17, 17, 17.5, *range(22, 30)])
    other = tmp_path / "base.mp4"
    render_preview(edit.model_copy(update={"transitions": ()}), str(other), 160, 90, 20)
    assert fixtures.audio(dest) == fixtures.audio(other)


def test_real_handles_use_untrimmed_frames(media, tmp_path):
    src = tmp_path / "frames.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", media[0], "-c:v", "libx264", "-qp", "0", str(src)],
        check=True,
        timeout=15,
    )
    edit = pair((str(src), *media[1:]), shortage="error", left_tail=2, right_head=2)
    dest = tmp_path / "handles.mp4"
    render_preview(edit, str(dest), 160, 90, 20)
    fixtures.assert_video(dest, [*range(5, 13), 15.5, 16.5, 17.5, 18.5, *range(22, 30)])


def test_effect_on_mapped_clip_and_gap(media, tmp_path):
    clip = fixtures.clip(media[0], 1.5, 1, "ramp")
    clip = TimelineClip.model_validate(
        {**clip.model_dump(), "effect_stack": {"effects": [{"kind": "opacity", "value": 0}]}}
    )
    edit = EditPlan(music_path=media[1], music_start=1, music_end=2.5, clips=[clip])
    dest = tmp_path / "black.mp4"
    render_preview(edit, str(dest), 160, 90, 20)
    fixtures.assert_video(dest, [None] * 30)


def test_ramp_preserves_selected_frames_through_transition(media, tmp_path):
    first = fixtures.clip(media[0], 1, 1, "ramp")
    second = fixtures.clip(media[0], 2, 1, "ordinary")
    edit = EditPlan(
        music_path=media[1],
        music_start=1,
        music_end=3,
        clips=[first, second],
        transition_fps=20,
        transitions=[dict(after_clip=0, duration_frames=4, mode="cut")],
    )
    dest = tmp_path / "ramp.mp4"
    render_preview(edit, str(dest), 160, 90, 20)
    fixtures.assert_video(dest, fixtures.expected_frames(first) + list(range(20, 40)))


def test_mapped_handle_refusal(media, tmp_path):
    edit = pair(media, right_head=1)
    edit.clips[1].time_map = TimeMap((TimeKeyframe(0, 1), TimeKeyframe(0.5, 1.5)))
    with pytest.raises(ValueError, match="extrapolate"):
        render_preview(edit, str(tmp_path / "bad.mp4"), 160, 90, 20)


def test_missing_head_rejected(media, tmp_path):
    edit = pair(media, right_head=2)
    edit.clips[1].source_start = 0
    edit.clips[1].source_end = 0.5
    with pytest.raises(ValueError, match="handles exceed"):
        render_preview(edit, str(tmp_path / "bad.mp4"), 160, 90, 20)


def test_producer_failure_preserves_destination(media, tmp_path):
    dest = tmp_path / "out.mp4"
    dest.write_bytes(b"existing")
    edit = pair(
        media,
        incoming={"effects": [{"kind": "blur", "sigma": 0.05, "perpendicular_ratio": 0, "angle_deg": 45}]},
    )
    with pytest.raises(ValueError, match="axis"):
        render_preview(edit, str(dest), 160, 90, 20)
    assert dest.read_bytes() == b"existing"
    assert not list(tmp_path.glob(".clipflow-preview-*"))


def test_rate_mismatch_before_probe(tmp_path):
    edit = pair(("missing", "song", "voice"))
    with pytest.raises(ValueError, match="transition_fps"):
        render_preview(edit, str(tmp_path / "out.mp4"), 160, 90, 30)


def test_png_matte_coverage_and_inversion(tmp_path):
    import cv2
    import numpy as np

    from clipflow.contracts.transition import TrackMatte
    from clipflow.rendering.matte import matte_frames

    path = tmp_path / "gate.png"
    rgba = np.array([[[0, 0, 255, 128], [255, 255, 255, 0]]], dtype=np.uint8)
    path.write_bytes(cv2.imencode(".png", rgba)[1].tobytes())
    for channel, value in [("alpha", 128 / 255), ("luma", 0.2126 * 128 / 255)]:
        for reverse in (True, False):
            matte = TrackMatte(asset_path=str(path), mode=channel + ("_inverted" if reverse else ""))
            first, last = matte_frames(matte, 2, 2, 1)
            expected = np.array([[value, 0]])
            np.testing.assert_allclose(first, 1 - expected if reverse else expected, atol=1e-6)
            np.testing.assert_array_equal(first, last)


def test_video_matte_offset_shortage_and_opaque_alpha(media):
    from clipflow.contracts.transition import TrackMatte
    from clipflow.rendering.matte import matte_frames

    source = str(media[0])
    matte = TrackMatte(asset_path=source, mode="luma")
    first, second = matte_frames(matte, 2, 4, 4)
    assert (first != second).any()
    assert (
        next(matte_frames(TrackMatte(asset_path=source, mode="luma", start_frame=1), 1, 4, 4)) == second
    ).all()
    with pytest.raises(ValueError, match="shorter"):
        list(matte_frames(matte, 1000, 4, 4))
    with pytest.raises(ValueError, match="alpha"):
        next(matte_frames(TrackMatte(asset_path=source, mode="alpha"), 1, 4, 4))
