"""Feed clip-local source pictures into an editable FFmpeg preview."""

import json
import subprocess
import tempfile
from collections import OrderedDict
from contextlib import closing
from math import isfinite
from typing import Iterator, Mapping

import numpy as np

from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.contracts.retiming import preview_frame
from clipflow.contracts.time_map import TimeKeyframe, TimeMap
from clipflow.rendering.effect_pipe import write_effect_frames
from clipflow.rendering.frame_selector import select_mapped_frames
from clipflow.rendering.interpolation import InterpolationSession
from clipflow.rendering.source_clock import SourceVideoClock


def _duration(path: str) -> float:
    """Check the supported SDR input layout and read the video duration."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration,pix_fmt,color_range,color_transfer,sample_aspect_ratio:stream_side_data=rotation",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=60,
        check=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError("Missing source video stream.")
    info = streams[0]
    if (
        info.get("pix_fmt") != "yuv420p"
        or info.get("color_range") == "pc"
        or info.get("color_transfer") in {"smpte2084", "arib-std-b67"}
        or info.get("sample_aspect_ratio", "1:1") not in {"1:1", "N/A", "0:1"}
        or any(s.get("rotation", 0) % 360 for s in info.get("side_data_list", []))
    ):
        raise ValueError("Effects require upright square-pixel limited-range SDR YUV420P.")
    return float(info.get("duration", "nan"))


def _fit(frame, width: int, height: int) -> np.ndarray:
    """Fit to an even I420 canvas, centering on the chroma grid."""
    ratio = min(width / frame.width, height / frame.height)
    w, h = (max(2, 2 * round(size * ratio / 2)) for size in (frame.width, frame.height))
    raw = frame.reformat(width=w, height=h, format="yuv420p").to_ndarray()
    if (w, h) == (width, height):
        return raw
    x, y = (width - w) // 4 * 2, (height - h) // 4 * 2
    canvas = np.full((height * 3 // 2, width), 128, np.uint8)
    canvas[:height] = 16
    canvas[y : y + h, x : x + w] = raw[:h]
    uv = canvas[height:].reshape(2, height // 2, width // 2)
    uv[:, y // 2 : (y + h) // 2, x // 2 : (x + w) // 2] = raw[h:].reshape(2, h // 2, w // 2)
    return canvas


def _pictures(
    clip: TimelineClip,
    index: int,
    clock: SourceVideoClock,
    first: int,
    count: int,
    head: int,
    tail: int,
    width: int,
    height: int,
) -> Iterator[np.ndarray]:
    """Keep the mapped selector and its diagnostics local to each active shot."""
    curve = clip.time_map
    session = None
    if curve is None:
        stride = (clip.source_end - clip.source_start) / count
        # Avoid falling one picture behind at a rounded PTS boundary.
        start = max(0.0, clip.source_start - head * stride) + 1e-9
        end = clip.source_end + tail * stride + 1e-9
        curve = TimeMap((TimeKeyframe(0, start), TimeKeyframe(clip.clip_duration, end)))
    else:
        session = InterpolationSession()
        session.begin_clip(index, first)
    with closing(
        select_mapped_frames(
            clip.asset_path,
            curve,
            count + head + tail,
            clock,
            interpolation=clip.interpolation,
            session=session,
        )
    ) as frames:
        for item in frames:
            if session is not None:
                session.observe(item)
            yield _fit(item.frame, width, height)


def _ranges(plan: EditPlan, fps: int):
    """Validate consumed handles before launching the encoder."""
    bounds = {}
    for step, w in zip(plan.transitions, plan.transition_windows()):
        bounds.setdefault(step.after_clip, [0, 0])[1] = w.required_tail - w.held_tail
        bounds.setdefault(step.after_clip + 1, [0, 0])[0] = w.required_head - w.held_head
    durations = {name: _duration(name) for name in dict.fromkeys(c.asset_path for c in plan.clips)}
    for index, clip in enumerate(plan.clips):
        head, tail = bounds.get(index, (0, 0))
        first = preview_frame(clip.timeline_start, plan.music_start, fps)
        count = preview_frame(clip.timeline_end, plan.music_start, fps) - first
        if clip.time_map is not None and (head or tail):
            raise ValueError("Mapped clips cannot extrapolate source handles. Use explicit holds or cuts.")
        stride = (clip.source_end - clip.source_start) / count
        duration = durations[clip.asset_path]
        if tail and not isfinite(duration):
            raise ValueError("Cannot verify the outgoing handle without video duration.")
        if clip.source_start - head * stride < -1e-9 or clip.source_end + tail * stride > duration + 1e-6:
            raise ValueError(f"Clip {index} or its handles exceed the source video.")
        yield first, count, head, tail


def render_effect_preview(
    cmd: list[str], plan: EditPlan, clocks: Mapping[str, SourceVideoClock], width: int, height: int, fps: int
) -> subprocess.CompletedProcess:
    """Stream the edit with at most two live clip readers and one encoder."""
    ranges = list(_ranges(plan, fps))
    readers = OrderedDict()

    def read(index: int, position: int) -> np.ndarray:
        if index not in readers:
            if len(readers) == 2:
                readers.popitem(last=False)[1][0].close()
            clip = plan.clips[index]
            first, count, head, tail = ranges[index]
            frames = _pictures(clip, index, clocks[clip.asset_path], first, count, head, tail, width, height)
            readers[index] = (frames, first - head - 1, None)
        readers.move_to_end(index)
        frames, last, picture = readers[index]
        if position == last and picture is not None:
            return picture
        if position != last + 1:
            raise ValueError("Noncontiguous effect source request.")
        picture = next(frames, None)
        if picture is None:
            raise ValueError("Missing effect source frame.")
        readers[index] = (frames, position, picture)
        return picture

    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as process,
    ):
        try:
            with process.stdin as stream:
                write_effect_frames(stream, plan, width, height, fps, read)
            code = process.wait()
        except BaseException as exc:
            process.kill()
            process.wait()
            if isinstance(exc, BrokenPipeError):
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace") or "Effect pipe closed.") from exc
            raise
        finally:
            for frames, _, _ in readers.values():
                frames.close()
        log.seek(0)
        return subprocess.CompletedProcess(cmd, code, stderr=log.read().decode(errors="replace"))
