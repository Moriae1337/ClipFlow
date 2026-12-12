import json
import os
import subprocess

import cv2
import numpy as np
import pytest
import soundfile as sf

from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.rendering.renderer import render_preview


@pytest.fixture
def synthetic_render_assets(tmp_path):
    video_path = str(tmp_path / "synthetic_vid.mp4")
    audio_path = str(tmp_path / "synthetic_aud.wav")
    output_path = str(tmp_path / "output_preview.mp4")

    # Generate 5s video
    fps = 30.0
    width, height = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    for i in range(150):
        frame = np.full((height, width, 3), (i * 1.5, 100, 150), dtype=np.uint8)
        out.write(frame)
    out.release()

    # Generate 5s audio
    sr = 22050
    t = np.linspace(0, 5.0, int(sr * 5.0), endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(audio_path, audio, sr)

    return video_path, audio_path, output_path


@pytest.mark.parametrize(
    ("speed", "duration"),
    [
        (0.5, 4.0),
        (1.0, 2.0),
        (2.0, 1.0),
    ],
)
def test_render_playback_speed(
    synthetic_render_assets,
    speed,
    duration,
):
    video_path, audio_path, output_path = synthetic_render_assets

    clip = TimelineClip(
        asset_path=video_path,
        source_start=0.0,
        source_end=2.0,
        timeline_start=0.0,
        timeline_end=duration,
        speed=speed,
    )

    plan = EditPlan(
        music_path=audio_path,
        music_start=0.0,
        music_end=duration,
        clips=[clip],
    )

    render_preview(
        plan,
        output_path,
        scale_width=320,
        scale_height=240,
        fps=30,
    )

    cap = cv2.VideoCapture(output_path)
    try:
        assert cap.isOpened()

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert frame_count == round(duration * 30)

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_count * 0.75))
        ok, frame = cap.read()
        assert ok

        blue = float(frame[:, :, 0].mean())
        assert blue == pytest.approx(67.5, abs=10)
    finally:
        cap.release()


def test_render_preview(synthetic_render_assets):
    video_path, audio_path, output_path = synthetic_render_assets

    clips = [
        TimelineClip(asset_path=video_path, source_start=0.0, source_end=1.0, timeline_start=0.0, timeline_end=1.0),
        TimelineClip(asset_path=video_path, source_start=1.0, source_end=2.0, timeline_start=1.0, timeline_end=2.0),
    ]

    edit_plan = EditPlan(music_path=audio_path, music_start=0.0, music_end=2.0, clips=clips)

    rendered_file = render_preview(edit_plan, output_path, scale_width=640, scale_height=360, fps=30)

    assert os.path.exists(rendered_file)
    assert os.path.getsize(rendered_file) > 0

    # Read back rendered video via OpenCV
    cap = cv2.VideoCapture(rendered_file)
    assert cap.isOpened()
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    assert frame_count > 0


def test_a_whole_song_of_clips_renders_past_the_windows_command_limit(synthetic_render_assets, tmp_path):
    # Live 9e3bbd47: 173 clips gave a 40k-character graph and "The filename or extension is too long".
    from clipflow.rendering.commands import _assemble_preview_command
    from clipflow.rendering.renderer import _resolve_seek_timestamps
    from clipflow.rendering.timeline import _preview_video_parts

    video, _, output = synthetic_render_assets
    music = str(tmp_path / "song.wav")
    sf.write(music, np.zeros(8000 * 37), 8000)
    clips = [TimelineClip(asset_path=video, source_start=(i % 20) * .2, source_end=(i % 20) * .2 + .2,
                          timeline_start=i * .2, timeline_end=i * .2 + .2) for i in range(180)]
    plan = EditPlan(music_path=music, music_start=0, music_end=36, clips=clips)
    parts, frames = _preview_video_parts(plan, 160, 90, 10)
    graph = _assemble_preview_command(plan, output, 160, 90, 10, parts, frames, _resolve_seek_timestamps(plan))
    assert len(graph[graph.index("-filter_complex") + 1]) > 32767
    render_preview(plan, output, scale_width=160, scale_height=90, fps=10)
    duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                              "-of", "csv=p=0", output]))
    assert duration == pytest.approx(36, abs=0.2)


def test_render_preview_empty_clips_error(tmp_path):
    output_path = str(tmp_path / "output.mp4")
    edit_plan = EditPlan(music_path="audio.wav", music_start=0.0, music_end=1.0, clips=[])

    with pytest.raises(ValueError, match="EditPlan contains no clips"):
        render_preview(edit_plan, output_path)


def test_dialogue_mix_limits_peaks_without_normalizing_music(synthetic_render_assets, monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace

    import clipflow.rendering.renderer as renderer
    from clipflow.rendering.source_clock import SourceVideoClock

    video, audio, output = synthetic_render_assets
    commands, graphs = [], []
    monkeypatch.setattr(renderer.SourceVideoClock, "from_source", lambda _: SourceVideoClock(Fraction(0)))
    def run(command, **kwargs):
        commands.append(command)
        with open(command[command.index("-/filter_complex") + 1], encoding="utf-8") as script:
            graphs.append(script.read())
        with open(command[-1], "wb") as staged:
            staged.write(b"rendered")
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(renderer.subprocess, "run", run)
    plan = EditPlan(music_path=audio, music_start=0, music_end=1, clips=[
        TimelineClip(asset_path=video, source_start=0, source_end=1, timeline_start=0, timeline_end=1)
    ], dialogue_overlays=[DialogueOverlay(asset_path=audio, source_start=0, source_end=.5, timeline_start=.1)])
    render_preview(plan, output)
    # The graph travels in a file: a whole-song graph exceeds the Windows command-line limit.
    assert "-filter_complex" not in commands[0]
    assert not os.path.exists(commands[0][commands[0].index("-/filter_complex") + 1])
    graph = graphs[0]
    assert "dynaudnorm=f=150:g=9" in graph
    assert "normalize=0,alimiter=limit=0.95:level=false:latency=1,afade=t=out:st=0.750:d=0.250[outa]" in graph


def test_music_dips_softly_under_dialogue(synthetic_render_assets, tmp_path):
    video, music, output = synthetic_render_assets
    silent_voice = str(tmp_path / "silent_voice.wav")
    sf.write(silent_voice, np.zeros(22050), 22050)
    plan = EditPlan(music_path=music, music_start=0, music_end=4, clips=[
        TimelineClip(asset_path=video, source_start=0, source_end=4, timeline_start=0, timeline_end=4)
    ], dialogue_overlays=[DialogueOverlay(asset_path=silent_voice, source_start=0, source_end=1, timeline_start=0.8)])
    render_preview(plan, output, scale_width=320, scale_height=240, fps=30)
    decoded = str(tmp_path / "mix.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", output, "-ac", "1", "-ar", "22050", decoded], check=True)
    mix, sr = sf.read(decoded)

    def level_db(start, end):
        part = mix[int(start * sr):int(end * sr)]
        return 20 * np.log10(np.sqrt(np.mean(part**2)))

    # The silent voice leaves only music: full level before the line, a soft dip during it (-4 dB,
    # down to -8 dB in the voice band), back to full after the 1.2 s release and before the closing fade.
    full = level_db(0.05, 0.35)
    assert -8.5 < level_db(1.0, 1.6) - full < -3.5
    assert level_db(3.05, 3.45) - full == pytest.approx(0.0, abs=1.0)
    assert level_db(3.85, 3.95) - full < -10


@pytest.mark.parametrize("rate,offset_frames", [("30", 0), ("30", 1), ("30", 3), ("30000/1001", 1)])
@pytest.mark.parametrize("container_offset", [0, 2])
def test_preview_starts_at_video_relative_scene_boundary(synthetic_render_assets, tmp_path, rate, offset_frames, container_offset):
    """A video stream offset must not introduce a frame from the preceding shot."""
    from fractions import Fraction

    _, audio_path, output_path = synthetic_render_assets
    source = tmp_path / "offset_source.mp4"
    frame_duration = float(1 / Fraction(rate))
    offset = offset_frames * frame_duration
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=red:s=320x240:r={rate}:d=1",
        "-f", "lavfi", "-i", f"color=c=lime:s=320x240:r={rate}:d=1",
        "-f", "lavfi", "-i", f"color=c=blue:s=320x240:r={rate}:d=1",
        "-i", audio_path,
        "-filter_complex",
        "[0:v]trim=end_frame=3,setpts=PTS-STARTPTS[r];"
        "[1:v]trim=end_frame=1,setpts=PTS-STARTPTS[g];"
        "[2:v]trim=end_frame=11,setpts=PTS-STARTPTS[b];"
        f"[r][g][b]concat=n=3:v=1:a=0,setpts=(N+{offset_frames})/(({rate})*TB)[v]",
        "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-crf", "0",
        "-fps_mode", "passthrough", "-video_track_timescale", str(Fraction(rate).numerator),
        "-c:a", "aac", "-shortest", "-output_ts_offset", str(container_offset), str(source),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=start_time,avg_frame_rate,r_frame_rate:frame=best_effort_timestamp_time", "-of", "json", str(source),
    ]))
    # MP4 edit lists may quantize the initial stream offset to milliseconds.
    assert abs(float(metadata["streams"][0]["start_time"]) - offset - container_offset) < 1e-3
    stream_rate = metadata["streams"][0].get("r_frame_rate") or metadata["streams"][0]["avg_frame_rate"]
    assert abs(float(Fraction(stream_rate)) - float(Fraction(rate))) < 0.01
    pts = [float(frame["best_effort_timestamp_time"]) for frame in metadata["frames"]]
    assert len(pts) == 15
    assert all(abs((b - a) - frame_duration) < 2e-6 for a, b in zip(pts, pts[1:]))
    start = round(3 * frame_duration, 6)
    plan = EditPlan(music_path=audio_path, music_start=0, music_end=0.2, clips=[
        TimelineClip(asset_path=str(source), source_start=start, source_end=start + 0.2,
                     timeline_start=0, timeline_end=0.2),
    ])
    render_preview(plan, output_path, scale_width=320, scale_height=240)
    capture = cv2.VideoCapture(output_path)
    ok, first = capture.read()
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    assert ok
    blue, green, red = first.mean(axis=(0, 1))
    assert green > 200 and red < 30 and blue < 30, "Preview missed the single green boundary frame"
    assert count == 6


@pytest.fixture
def mixed_rate_sources(tmp_path, synthetic_render_assets):
    """Three silent camera files with distinct rates and media-clock origins."""
    sources = []
    for index, (color, rate) in enumerate(zip(("red", "lime", "blue"), ("24", "30", "30000/1001"))):
        source = tmp_path / f"camera-{index}.mp4"
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r={rate}:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            "-output_ts_offset", str(index), str(source),
        ], check=True, capture_output=True, text=True)
        sources.append(str(source))
    return sources, synthetic_render_assets[1]


def _decoded_colors(path):
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened()
    colors = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            bgr = frame.mean(axis=(0, 1))
            assert max(bgr) > 200, "Missing or unexpected dark frame"
            colors.append(int(np.argmax(bgr)))
    finally:
        capture.release()
    return colors


@pytest.mark.parametrize("fps,frame_budgets", [
    (24, (8, 9, 8, 9, 8, 8, 9, 8, 9)),
    (30, (10, 11, 10, 11, 10, 11, 10, 11, 10)),
])
def test_multisource_output_decoded_frame_budget(mixed_rate_sources, tmp_path, fps, frame_budgets):
    """Output rate inference must not discard a final frame after concatenation."""
    from fractions import Fraction

    sources, music = mixed_rate_sources
    clips = [TimelineClip(
        asset_path=sources[i % 3], source_start=.2, source_end=.55,
        timeline_start=i * .35, timeline_end=(i + 1) * .35,
    ) for i in range(9)]
    plan = EditPlan(music_path=music, music_start=0, music_end=9 * .35, clips=clips)
    output = tmp_path / "mixed-preview.mp4"
    render_preview(plan, str(output), scale_width=320, scale_height=180, fps=fps)

    # Literal budgets are independently calculated from global output boundaries.
    expected = [(2, 1, 0)[i % 3] for i, count in enumerate(frame_budgets) for _ in range(count)]
    assert _decoded_colors(output) == expected
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames,avg_frame_rate,duration:frame=best_effort_timestamp_time",
        "-of", "json", str(output),
    ]))
    stream = probe["streams"][0]
    assert int(stream["nb_read_frames"]) == sum(frame_budgets)
    assert Fraction(stream["avg_frame_rate"]) == fps
    assert abs(float(stream["duration"]) - sum(frame_budgets) / fps) < 1e-5
    pts = [float(frame["best_effort_timestamp_time"]) for frame in probe["frames"]]
    assert pts[0] == 0
    assert all(abs((b - a) - 1 / fps) < 2e-6 for a, b in zip(pts, pts[1:]))


def test_video_alignment_with_nonzero_music_origin_and_silent_sources(mixed_rate_sources, tmp_path):
    """Silent camera inputs keep their order when the music starts later."""
    sources, music = mixed_rate_sources
    origin = 1.25
    clips = [TimelineClip(
        asset_path=source, source_start=.2, source_end=.7,
        timeline_start=origin + i * .5, timeline_end=origin + (i + 1) * .5,
    ) for i, source in enumerate(sources)]
    plan = EditPlan(music_path=music, music_start=origin, music_end=origin + 1.5, clips=clips)
    output = tmp_path / "music-origin-preview.mp4"
    render_preview(plan, str(output), scale_width=320, scale_height=180, fps=30)
    assert _decoded_colors(output) == [2] * 15 + [1] * 15 + [0] * 15
