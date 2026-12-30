import shutil
import subprocess
from fractions import Fraction

import pytest

from clipflow.core.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap
from clipflow.editing.project.preview import render_preview
from clipflow.picture.rendering import mapped_renderer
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


def line(path, at):
    return DialogueOverlay(asset_path=str(path), source_start=0, source_end=0.5, timeline_start=at)


@pytest.mark.parametrize("duration,mode", [(1, "ramp")])
def test_dialogue_lock_before_probe(tmp_path, duration, mode):
    plan = EditPlan(
        music_path="missing",
        music_end=4,
        clips=[clip("missing", 1, duration, mode)],
        dialogue_overlays=[line("missing", 1.25)],
    )
    with pytest.raises(ValueError, match="dialogue"):
        render_preview(plan, str(tmp_path / "preview.mp4"))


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
    voice = root / "voice.wav"
    make_video(video)
    for path, hz in [(music, 440), (voice, 880)]:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={hz}:duration=6", str(path)],
            check=True,
            timeout=15,
        )
    return str(video), str(music), str(voice)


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
    return [select_frame(times, t).left for t in shot.time_map.sample_frames(round(shot.clip_duration * 20))]


@pytest.mark.parametrize("duration,mode", [(1, "ramp")])
def test_mapped_mp4(media, tmp_path, duration, mode):
    video, music, _ = media
    shot = clip(video, 1, duration, mode)
    plan = EditPlan(music_path=music, music_start=1, music_end=1 + duration, clips=[shot])
    output = tmp_path / "preview.mp4"
    assert render_preview(plan, str(output), 160, 90, 20) == str(output)
    assert_video(output, expected_frames(shot))


def test_ordinary_lead_and_gap_do_not_consume_pipe_frames(media, tmp_path):
    video, music, _ = media
    slow = clip(video, 2, 2, "slow")
    plan = EditPlan(
        music_path=music, music_start=1, music_end=4, clips=[clip(video, 1, 0.5, "ordinary"), slow]
    )
    output = tmp_path / "gap.mp4"
    render_preview(plan, str(output), 160, 90, 20)
    assert_video(output, list(range(20, 30)) + [None] * 10 + expected_frames(slow))


def audio(path):
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-f", "s16le", "pipe:1"], timeout=15
    )


def test_mixed_unordered_clips_keep_cuts_and_audio(media, tmp_path):
    video, music, voice = media
    first = clip(video, 1, 2, "slow")
    middle = clip(video, 3, 0.5, "ordinary")
    last = clip(video, 3.5, 1, "ramp")
    plan = EditPlan(
        music_path=music,
        music_start=1,
        music_end=4.5,
        clips=[last, first, middle],
        dialogue_overlays=[line(voice, 3)],
    )
    output = tmp_path / "mixed.mp4"
    render_preview(plan, str(output), 160, 90, 20)
    assert_video(output, expected_frames(first) + list(range(20, 30)) + expected_frames(last))
    baseline = tmp_path / "ordinary.mp4"
    render_preview(plan.model_copy(update={"clips": [middle]}), str(baseline), 160, 90, 20)
    received = audio(output)
    assert any(received) and received == audio(baseline)


@pytest.mark.parametrize("failure", ["short", "broken", "encoder"])
def test_failure_preserves_destination_and_removes_scratch(media, tmp_path, monkeypatch, failure):
    video, music, _ = media
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"old")
    plan = EditPlan(music_path=music, music_end=2, clips=[clip(video, 0, 2, "slow")])
    if failure == "encoder":
        plan.music_path = str(tmp_path / "missing.wav")
    else:

        def fail(stream, frames, *size):
            next(frames)
            if failure == "broken":
                raise BrokenPipeError("closed")
            return 0

        monkeypatch.setattr(mapped_renderer, "write_frames", fail)
    message = "Mapped preview failed" if failure == "broken" else None
    with pytest.raises(RuntimeError, match=message):
        render_preview(plan, str(output), 160, 90, 20)
    assert output.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("keys", [
    ((0, 0.25), (0.5, 1.5), (0.8, 1.5), (2, 0.1)),
    ((0, 1.9), (1, 0)),
    ((0, 0.5), (1, 0.5)),
])
def test_reverse_and_hold_show_the_requested_frames(media, tmp_path, keys):
    video, music, _ = media
    curve = TimeMap(tuple(TimeKeyframe(at, source) for at, source in keys))
    low, high = curve.source_range
    end = high if high > low else low + 0.1
    shot = TimelineClip(asset_path=video, source_start=low, source_end=end, timeline_start=1,
                        timeline_end=1 + keys[-1][0], time_map=curve)
    plan = EditPlan(music_path=music, music_start=1, music_end=1 + keys[-1][0], clips=[shot])
    output = tmp_path / "reverse.mp4"
    render_preview(plan, str(output), 160, 90, 20)
    last = round(high * 20) - (high > low)  # The highest source time is an exclusive end.
    assert_video(output, [min(frame, last) for frame in expected_frames(shot)])
