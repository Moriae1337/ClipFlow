import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.picture.rendering.clip_renderer import render_clips


@pytest.fixture
def video(tmp_path):
    path = str(tmp_path / "synthetic_vid.mp4")
    width, height = 320, 240
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    try:
        for i in range(150):
            out.write(np.full((height, width, 3), (i * 1.5, 100, 150), dtype=np.uint8))
    finally:
        out.release()
    return path


@pytest.fixture
def output(tmp_path):
    return str(tmp_path / "output_preview.mp4")


@pytest.fixture
def audio(tmp_path):
    audio_file = str(tmp_path / "synthetic_aud.wav")
    sr = 22050
    t = np.linspace(0, 5.0, int(sr * 5.0), endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(audio_file, audio, sr)

    return audio_file


@pytest.mark.parametrize("speed,duration", [(0.5, 4.0), (2.0, 1.0)])
def test_render_playback_speed(video, output, speed, duration):
    clip = TimelineClip(
        asset_path=video,
        source_start=0.0,
        source_end=2.0,
        timeline_start=0.0,
        timeline_end=duration,
        speed=speed,
    )

    plan = EditPlan(
        timeline_start=0.0,
        timeline_end=duration,
        clips=[clip],
    )

    render_clips(plan, Path(output), 320, 240, 30)

    cap = cv2.VideoCapture(output)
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


def _frame_timing(path, frame_duration):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=start_time,avg_frame_rate,r_frame_rate,nb_read_frames,duration:frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ]))
    pts = [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
    assert all(abs((b - a) - frame_duration) < 2e-6 for a, b in zip(pts, pts[1:]))
    return data["streams"][0], pts


@pytest.mark.parametrize("container_offset, rate, offset_frames", [(0, "30", 0), (0, "30", 2)])
def test_preview_starts_at_video_relative_scene_boundary(audio, output, tmp_path, rate, offset_frames, container_offset):
    """A video stream offset must not introduce a frame from the preceding shot."""
    source = tmp_path / "offset_source.mp4"
    frame_duration = float(1 / Fraction(rate))
    offset = offset_frames * frame_duration
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=red:s=320x240:r={rate}:d=1",
        "-f", "lavfi", "-i", f"color=c=lime:s=320x240:r={rate}:d=1",
        "-f", "lavfi", "-i", f"color=c=blue:s=320x240:r={rate}:d=1",
        "-i", audio,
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
    stream, pts = _frame_timing(source, frame_duration)
    # MP4 edit lists may quantize the initial stream offset to milliseconds.
    assert abs(float(stream["start_time"]) - offset - container_offset) < 1e-3
    stream_rate = stream.get("r_frame_rate") or stream["avg_frame_rate"]
    assert abs(float(Fraction(stream_rate)) - float(Fraction(rate))) < 0.01
    assert len(pts) == 15
    start = round(3 * frame_duration, 6)
    plan = EditPlan(timeline_start=0, timeline_end=0.2, clips=[
        TimelineClip(asset_path=str(source), source_start=start, source_end=start + 0.2,
                     timeline_start=0, timeline_end=0.2),
    ])
    render_clips(plan, Path(output), 320, 240, 30)
    capture = cv2.VideoCapture(output)
    ok, first = capture.read()
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    assert ok
    blue, green, red = first.mean(axis=(0, 1))
    assert green > 200 and red < 30 and blue < 30, "Preview missed the single green boundary frame"
    assert count == 6
