"""Reference media helpers for timing and Live tests."""

from bisect import bisect_left
from typing import Sequence

from clipflow.core.contracts.time_map import FrameSelection, _finite, reaches_frame


def select_frame(timestamps: Sequence[float], target_time: float) -> FrameSelection:
    """Bracket a target between strictly increasing presentation timestamps in seconds."""
    if not _finite(target_time):
        raise ValueError("Target time must be finite.")
    if len(timestamps) == 0:
        raise ValueError("At least one frame timestamp is required.")
    previous = -float("inf")
    for stamp in timestamps:
        if not _finite(stamp) or stamp <= previous:
            raise ValueError("Frame timestamps must be finite and strictly increasing.")
        previous = stamp
    right = bisect_left(timestamps, target_time)
    if right == len(timestamps):
        return FrameSelection(right - 1, right - 1, 0.0)
    if right == 0 or reaches_frame(target_time, timestamps[right]):
        return FrameSelection(right, right, 0.0)
    left = right - 1
    return FrameSelection(left, right, (target_time - timestamps[left]) / (timestamps[right] - timestamps[left]))


def minimal_mp4(tag: bytes) -> bytes:
    """The smallest file the Live folder accepts as a finished MP4."""
    return b"\0\0\0\x08ftyp" + b"\0\0\0\x08moov" + (8 + len(tag)).to_bytes(4, "big") + b"mdat" + tag


def make_movie(path, color=(60, 180, 230)):
    import av
    import numpy as np

    with av.open(str(path), "w") as stream:
        track = stream.add_stream("libx264", rate=24)
        track.width, track.height = 320, 180
        for i in range(96):
            image = np.zeros((180, 320, 3), np.uint8)
            image[60:110, i * 2 : i * 2 + 50] = color
            stream.mux(track.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        stream.mux(track.encode())


def make_plan(tmp_path):
    from clipflow.core.contracts.project import ProjectPlan

    plan = ProjectPlan(width=160, height=90, fps=24, edit=dict(
        music_path="media.mp4", music_start=0.25, music_end=1.75,
        clips=[dict(asset_path="media.mp4", source_start=i / 2, source_end=(i + 1) / 2,
                    timeline_start=0.25 + i / 2, timeline_end=0.75 + i / 2) for i in range(3)],
        dialogue_overlays=[dict(asset_path="media.mp4", source_start=0, source_end=0.2, timeline_start=0.75)],
    ))
    (tmp_path / "project.json").write_text(plan.model_dump_json())
    return plan


def make_media(tmp_path):
    import subprocess

    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "color=black:s=160x90:r=24:d=2,drawbox=color=white:t=fill:enable='gte(t,1)'",
        "-f", "lavfi", "-i", "sine=f=880:d=2,volume=0:enable='lt(t,1)'",
        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(tmp_path / "media.mp4"),
    ], check=True)
