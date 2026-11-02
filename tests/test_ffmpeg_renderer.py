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
    commands = []
    monkeypatch.setattr(renderer.SourceVideoClock, "from_source", lambda _: SourceVideoClock(Fraction(0)))
    def run(command, **kwargs):
        commands.append(command)
        with open(command[-1], "wb") as staged:
            staged.write(b"rendered")
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(renderer.subprocess, "run", run)
    plan = EditPlan(music_path=audio, music_start=0, music_end=1, clips=[
        TimelineClip(asset_path=video, source_start=0, source_end=1, timeline_start=0, timeline_end=1)
    ], dialogue_overlays=[DialogueOverlay(asset_path=audio, source_start=0, source_end=.5, timeline_start=.1)])
    render_preview(plan, output)
    graph = commands[0][commands[0].index("-filter_complex") + 1]
    assert "dynaudnorm=f=150:g=9" in graph
    assert "normalize=0,alimiter=limit=0.95:level=false:latency=1[outa]" in graph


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
        "-show_entries", "stream=start_time,avg_frame_rate,r_frame_rate", "-of", "json", str(source),
    ]))
    # MP4 edit lists may quantize the initial stream offset to milliseconds.
    assert abs(float(metadata["streams"][0]["start_time"]) - offset - container_offset) < 1e-3
    stream_rate = metadata["streams"][0].get("r_frame_rate") or metadata["streams"][0]["avg_frame_rate"]
    assert abs(float(Fraction(stream_rate)) - float(Fraction(rate))) < 0.01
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
