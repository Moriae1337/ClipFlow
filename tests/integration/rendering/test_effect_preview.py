"""Verify source selection, holds, dialogue and staged output with real media."""

import subprocess

import pytest

from clipflow.core.contracts.effects.visual_recipe import TrackMatte
from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.time_map import TimeKeyframe, TimeMap
from clipflow.editing.project.preview import render_preview
from clipflow.picture.rendering.raster.matte import matte_frames
from tests.integration.rendering import test_mapped_renderer as fixtures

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


def test_framing_crops_source_pixels(media, tmp_path):
    source = tmp_path / "columns.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "nullsrc=size=320x180:rate=20:duration=1,geq=lum='16+200*mod(floor(X/2)\\,2)*gt(X\\,159)':cb=128:cr=128",
         "-pix_fmt", "yuv420p", "-c:v", "ffv1", str(source)],
        check=True, timeout=15,
    )
    base = dict(asset_path=str(source), source_start=0, source_end=0.5, timeline_start=1, timeline_end=1.5)
    assert TimelineClip(**base).model_dump(mode="json")["framing"] is None
    seen = {}
    for x in (0, 1):
        plan = EditPlan(music_path=media[1], music_start=1, music_end=1.5,
                        clips=[TimelineClip(**base, framing=dict(x=x, y=0.5))])
        output = tmp_path / f"{x}.mp4"
        render_preview(plan, str(output), 90, 160, 20)
        import av

        with av.open(str(output)) as container:
            seen[x] = next(container.decode(video=0)).to_ndarray()[:160]
    assert seen[0].shape == (160, 90) and seen[0].max() < 20  # The dark left side, without bars or a squeeze.
    assert seen[1].std() > 40  # Two-pixel columns survive only when the crop comes from the source.


def test_parallel_frames_keep_order_and_report_the_earliest_failure():
    from functools import partial
    from threading import Barrier

    from clipflow.picture.rendering.effect_preview import _packed_frames

    met = Barrier(2, timeout=20)

    def work(item):
        if item < 2:
            met.wait()
        if item in (4, 5):
            raise ValueError(f"frame {item}")
        return item * 10

    assert list(_packed_frames(partial(work, i) for i in range(3))) == [0, 10, 20]
    done = []
    with pytest.raises(ValueError, match="frame 4"):
        for value in _packed_frames(partial(work, i) for i in range(3, 9)):
            done.append(value)
    assert done == [30]
