import shutil
import subprocess
from fractions import Fraction

import pytest

from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap, select_frame
from clipflow.rendering import mapped_renderer
from clipflow.rendering.renderer import render_preview


def clip(path, start, duration, mode):
    origin = 1.0 if mode == "ordinary" else 0.0
    end = origin + duration if mode == "ordinary" else 1.0
    mapping = None
    if mode != "ordinary":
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


@pytest.mark.parametrize("duration,mode", [(2, "slow"), (0.5, "fast"), (1, "ramp")])
def test_dialogue_lock_before_probe(tmp_path, duration, mode):
    plan = EditPlan(
        music_path="missing",
        music_end=4,
        clips=[clip("missing", 1, duration, mode)],
        dialogue_overlays=[line("missing", 1.25)],
    )
    with pytest.raises(ValueError, match="dialogue"):
        render_preview(plan, str(tmp_path / "preview.mp4"))


def test_identity_map_allows_dialogue():
    plan = EditPlan(
        music_path="music",
        music_end=2,
        clips=[clip("video", 1, 1, "linear")],
        dialogue_overlays=[line("voice", 1)],
    )
    mapped_renderer._validate_dialogue(plan)


def make_video(path, width=160, fmt="yuv420p"):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"nullsrc=size={width}x90:rate=20:duration=2,geq=lum='24+5*N':cb=128:cr=128",
            "-pix_fmt",
            fmt,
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


@pytest.mark.parametrize("duration,mode", [(2, "slow"), (0.5, "fast"), (1, "ramp")])
def test_mapped_mp4(media, tmp_path, duration, mode):
    video, music, _ = media
    shot = clip(video, 1, duration, mode)
    plan = EditPlan(music_path=music, music_start=1, music_end=1 + duration, clips=[shot])
    output = tmp_path / "preview.mp4"
    assert render_preview(plan, str(output), 160, 90, 20) == str(output)
    assert_video(output, expected_frames(shot))


@pytest.mark.parametrize(
    "source_start, expected_first",
    [(1.0, 20), (1.002, 20), (1.048, 21)],
)
def test_fractional_trim(media, tmp_path, source_start, expected_first):
    from pathlib import Path

    from clipflow.application.editing.dialogue_sync import DialogueBinding, align_dialogue
    from clipflow.application.mcp.workspace import Workspace

    video, music, voice = media

    ordinary = clip(video, 1, 0.5, "ordinary")
    ordinary = ordinary.model_copy(
        update={
            "source_start": source_start,
            "source_end": source_start + 0.5,
        }
    )

    slow = clip(video, 1.5, 2, "slow")
    plan = EditPlan(
        music_path=music,
        music_start=1,
        music_end=3.5,
        clips=[ordinary, slow],
        dialogue_overlays=[line(voice, 1)],
    )

    output = tmp_path / "fractional.mp4"
    render_preview(plan, str(output), 160, 90, 20)

    legacy = 20 if source_start == 1 else 21
    assert_video(output, list(range(legacy, legacy + 10)) + expected_frames(slow))
    binding = DialogueBinding(clip=0, overlay=0, stem_origin=expected_first / 20)
    result = align_dialogue(Workspace(Path(video).parent), plan, [binding], 20, apply=True)
    assert result["applied"]
    adjusted = EditPlan.model_validate(result["plan"])
    assert plan.clips[0].source_start == source_start
    assert adjusted.dialogue_overlays[0].timeline_start == pytest.approx(1)
    render_preview(adjusted, str(output), 160, 90, 20)
    expected = list(range(expected_first, expected_first + 10))
    assert_video(output, expected + expected_frames(slow))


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


@pytest.mark.parametrize("width,fmt,message", [(128, "yuv420p", "dimensions"), (160, "yuv444p", "SDR")])
def test_unsupported_mapped_inputs(media, tmp_path, width, fmt, message):
    video, music, _ = media
    other = tmp_path / "other.mkv"
    make_video(other, width, fmt)
    plan = EditPlan(
        music_path=music, music_end=2, clips=[clip(video, 0, 1, "ramp"), clip(other, 1, 1, "ramp")]
    )
    with pytest.raises(ValueError, match=message):
        render_preview(plan, str(tmp_path / "out.mp4"), 160, 90, 20)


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
    with pytest.raises(RuntimeError):
        render_preview(plan, str(output), 160, 90, 20)
    assert output.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [output]
