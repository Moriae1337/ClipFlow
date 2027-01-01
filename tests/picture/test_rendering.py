import json
import shutil
import subprocess
from bisect import bisect_left
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap
from clipflow.picture.rendering.clip_renderer import render_clips
from clipflow.picture.rendering.frame_decoder import SourceVideoClock, decode_frames
from tests.helpers.evidence import select_frame


def clip(path, start, duration, mode):
    if mode == "ordinary":
        origin, end, mapping = 1.0, 1.0 + duration, None
    else:
        origin, end = 0.0, 1.0
        handle = TimeHandle(0.25) if mode == "ramp" else None
        mapping = TimeMap((TimeKeyframe(0, origin, outgoing=handle), TimeKeyframe(duration, end)))
    return TimelineClip(
        asset_path=str(path),
        source_start=origin,
        source_end=end,
        timeline_start=start,
        timeline_end=start + duration,
        time_map=mapping,
    )


def make_video(path):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=size=160x90:rate=20:duration=2,geq=lum='24+5*N':cb=128:cr=128",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
        timeout=15,
    )


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    pytest.importorskip("av")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("Requires FFmpeg and ffprobe")
    root = tmp_path_factory.mktemp("mapped")
    video = root / "input.mkv"
    music = root / "music.wav"
    make_video(video)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=6", str(music)],
        check=True,
        timeout=15,
    )
    return str(video), str(music)


def assert_video(output, expected):
    import av

    with av.open(str(output)) as container:
        frames = list(container.decode(video=0))
    assert len(frames) == len(expected)
    for i, (frame, identity) in enumerate(zip(frames, expected)):
        assert frame.pts * frame.time_base == Fraction(i, 20)
        target = 16 if identity is None else 24 + 5 * identity
        assert abs(frame.to_ndarray()[10, 10].item() - target) < 2.5, i


def expected_frames(shot):
    times = [i / 20 for i in range(40)]
    return [select_frame(times, t) for t in shot.time_map.sample_frames(round(shot.clip_duration * 20))]


def test_mixed_unordered_clips_keep_cuts(media, tmp_path):
    video, _ = media
    first = clip(video, 1, 2, "slow")
    middle = clip(video, 3, 0.5, "ordinary")
    last = clip(video, 3.5, 1, "ramp")
    plan = EditPlan(
        timeline_start=1,
        timeline_end=4.5,
        clips=[last, first, middle],
    )
    output = tmp_path / "mixed.mp4"
    render_clips(plan, output, 160, 90, 20)
    assert_video(output, expected_frames(first) + list(range(20, 30)) + expected_frames(last))


def test_a_failed_encode_reports_ffmpeg_and_leaves_no_video(media, tmp_path):
    output = tmp_path / "missing/preview.mp4"
    with pytest.raises(RuntimeError, match="could not encode"):
        render_clips(EditPlan(timeline_end=2, clips=[clip(media[0], 0, 2, "slow")]), output, 160, 90, 20)
    assert not output.parent.exists()


@pytest.mark.parametrize("keys", [
    ((0, 0.25), (0.5, 1.5), (0.8, 1.5), (2, 0.1)),
    ((0, 1.9), (1, 0)),
    ((0, 0.5), (1, 0.5)),
])
def test_reverse_and_hold_show_the_requested_frames(media, tmp_path, keys):
    video, _ = media
    curve = TimeMap(tuple(TimeKeyframe(at, source) for at, source in keys))
    low, high = curve.source_range
    end = high if high > low else low + 0.1
    shot = TimelineClip(asset_path=video, source_start=low, source_end=end, timeline_start=1,
                        timeline_end=1 + keys[-1][0], time_map=curve)
    plan = EditPlan(timeline_start=1, timeline_end=1 + keys[-1][0], clips=[shot])
    output = tmp_path / "reverse.mp4"
    render_clips(plan, output, 160, 90, 20)
    last = round(high * 20) - (high > low)  # The highest source time is an exclusive end.
    assert_video(output, [min(frame, last) for frame in expected_frames(shot)])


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
        plan = EditPlan(timeline_start=1, timeline_end=1.5,
                        clips=[TimelineClip(**base, framing=dict(x=x, y=0.5))])
        output = tmp_path / f"{x}.mp4"
        render_clips(plan, output, 90, 160, 20)
        import av

        with av.open(str(output)) as container:
            seen[x] = next(container.decode(video=0)).to_ndarray()[:160]
    assert seen[0].shape == (160, 90) and seen[0].max() < 20  # The dark left side, without bars or a squeeze.
    assert seen[1].std() > 40  # Two-pixel columns survive only when the crop comes from the source.


@pytest.fixture(scope="module", params=["constant", "offset", "variable"])
def source(request, tmp_path_factory):
    av = pytest.importorskip("av")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg tools required for decoder integration tests")
    path = str(tmp_path_factory.mktemp("frame-decoder") / "source.mp4")
    timing = {"constant": "N", "offset": "N+25", "variable": "N+floor(N/3)"}[request.param]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=25:duration=2",
            "-vf",
            f"setpts={timing}",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-g",
            "6",
            "-bf",
            "2",
            "-sc_threshold",
            "0",
            path,
        ],
        check=True,
    )
    clock = SourceVideoClock.from_source(path)
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "stream=time_base:frame=pts",
                "-of",
                "json",
                path,
            ]
        )
    )
    tick = Fraction(probe["streams"][0]["time_base"])
    pts = [int(frame["pts"]) for frame in probe["frames"]]
    times = [float(t * tick - clock.start_timestamp) for t in pts]
    assert len(times) == 50 and times[0] == 0
    assert (clock.start_timestamp != 0) == (request.param == "offset")
    assert (len({b - a for a, b in zip(pts, pts[1:])}) > 1) == (request.param == "variable")
    with av.open(path) as container:
        reference = [(frame.pts, frame.to_ndarray().tobytes()) for frame in container.decode(video=0)]
    assert [t for t, _ in reference] == pts
    return path, clock, times, reference


@pytest.mark.parametrize("position", [pytest.param((20, 30), id="between"), pytest.param((0, 1), id="first-gap")])
def test_seek_matches_sequential_frames_and_ffprobe(source, position):
    path, clock, times, reference = source
    start, end = ((times[i] + times[i + 1]) / 2 for i in position)
    expected = slice(max(0, bisect_left(times, start) - 1), bisect_left(times, end) + 1)
    decoded = list(decode_frames(path, start, end, clock))
    assert [(item.frame.pts, item.frame.to_ndarray().tobytes()) for item in decoded] == reference[expected]
    assert [item.timestamp for item in decoded] == pytest.approx(times[expected], abs=1e-6)


def plan(mode="off"):
    clip = TimelineClip(
        asset_path="input.mkv",
        source_start=0,
        source_end=1,
        timeline_start=0,
        timeline_end=2,
        interpolation=mode,
        time_map=TimeMap((TimeKeyframe(0, 0), TimeKeyframe(2, 1))),
    )
    return EditPlan(timeline_end=2, clips=[clip])


def _prepare(media, edit):
    from tests.helpers.compact import client, report

    root = Path(media[0]).parent
    request = dict(plan=edit.model_dump(mode="json"), width=160, height=90, fps=20)
    result = report(client(root), "edit_visuals", action="prepare_video", options=request)
    assert result["frame_count"] == 40
    assert (root / result["output"]).stat().st_size > 0
    assert EditPlan.model_validate_json((root / result["plan"]).read_text()) == edit
    return result


def test_mcp_prepares_video_and_replayable_snapshot(media, monkeypatch):
    from clipflow.picture.rendering.enhance import interpolation

    monkeypatch.setattr(interpolation, "_load", lambda name: SimpleNamespace(interpolate=lambda a, b, t: b))
    report = _prepare(media, plan(mode="rife"))
    assert report["mapped_decisions"]["rife"] == 19
    assert report["mapped_decisions"]["boundary"] == 1
