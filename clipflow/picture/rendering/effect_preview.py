"""Render source pictures through editable effect stacks into FFmpeg."""

import json
import subprocess
import tempfile
from collections import OrderedDict
from contextlib import closing
from math import isfinite
from typing import Any, BinaryIO, Callable, Generator, Iterator, Mapping, Optional

import cv2
import numpy as np

from clipflow.core import processes
from clipflow.core.contracts.plan import EditPlan, Framing, TimelineClip
from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.contracts.time_map import TimeKeyframe, TimeMap
from clipflow.picture.rendering.animation_video import in_order
from clipflow.picture.rendering.compositor import render_transition_frame
from clipflow.picture.rendering.enhance.interpolation import InterpolationSession
from clipflow.picture.rendering.frame_decoder import raw_video_input
from clipflow.picture.rendering.frame_timeline import SourceVideoClock, timeline_video_parts
from clipflow.picture.rendering.mapped_renderer import select_mapped_frames
from clipflow.picture.rendering.pixel.engine import render_picture
from clipflow.picture.rendering.pixel.engine import unpack_i420 as _layer
from clipflow.picture.rendering.raster.displace import MapReader
from clipflow.picture.rendering.raster.matte import matte_frames
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, render_stack


def _pack(image: np.ndarray) -> np.ndarray:
    """Composite residual transparency over limited-range black and average chroma."""
    h, w = image.shape[:2]
    alpha = cv2.extractChannel(image, 3)
    # Working per plane avoids several full-frame temporaries; opaque pictures need no backing.
    residual = None if np.min(alpha) == 1 and np.max(alpha) == 1 else 1 - alpha
    planes = [cv2.extractChannel(image, i) for i in range(3)]
    if residual is not None:
        for plane, black in zip(planes, (16, 128, 128)):
            plane += residual * np.float32(black)
    # Resize both chroma planes in one call: OpenCV rounds single-channel area averages differently.
    chroma = cv2.resize(cv2.merge(planes[1:]), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    frame = np.empty((h * 3 // 2, w), np.uint8)
    for target, plane in ((frame[:h], planes[0]), (frame[h:].reshape(2, h // 2, w // 2), chroma.transpose(2, 0, 1))):
        np.rint(plane, out=plane)
        np.clip(plane, 0, 255, out=plane)
        target[...] = plane
    return frame


class _EffectPictures:
    """Prepare a plan's output pictures in order. Transitions share one track-matte reader and map reader."""

    def __init__(self, plan: EditPlan, width: int, height: int, fps: int, read_frame):
        self.plan = plan
        self.width, self.height = width, height
        self.shape = (height * 3 // 2, width)
        self.read_frame = read_frame
        self.maps = MapReader()
        self.parts, total = timeline_video_parts(plan, fps)
        self.spans = {}
        cursor = 0
        for part in self.parts:
            if part.input_index is not None:
                self.spans[part.input_index] = (cursor, part.frame_count)
            cursor += part.frame_count
        if cursor != total:
            raise ValueError("Inconsistent quantized timeline.")

    def read(self, index: int, position: int) -> np.ndarray:
        raw = self.read_frame(index, position)
        if not isinstance(raw, np.ndarray) or raw.shape != self.shape or raw.dtype != np.uint8:
            raise ValueError("Expected fitted uint8 YUV420P picture.")
        return raw

    def styled(self, index: int, position: int, as_layer: bool):
        """Return a finished float layer, or a function that waits for the packed frame."""
        raw = self.read(index, position)
        width, height, maps = self.width, self.height, self.maps
        stack = self.plan.clips[index].effect_stack
        if stack is None or not stack.effects:
            return _layer(raw, width, height)
        start, count = self.spans[index]
        # Source handles extend the picture, holding clip animation at its endpoint.
        frame = min(max(position - start, 0), count - 1)

        def fallback(image, op):
            return apply_sample(image, op, frame=frame, scope=id(stack), maps=maps, yuv=True, progress=frame / count)

        wait = render_picture(raw, width, height, stack, frame, count, fallback=fallback, as_layer=as_layer)
        if wait is not None:
            return wait() if as_layer else wait
        return render_stack(_layer(raw, width, height), stack, frame, frame_count=count, maps=maps, yuv=True)

    def _layer_at(self, index: int, position: int) -> np.ndarray:
        return self.styled(index, position, True)

    def _transition(self, step, window) -> Iterator[np.ndarray]:
        """Yield every frame of one transition, reading its matte alongside."""
        if step.track_matte is None:
            mattes: Generator[Optional[np.ndarray], None, None] = (None for _ in range(step.duration_frames))
        else:
            mattes = matte_frames(step.track_matte, step.duration_frames, self.width, self.height)
        with closing(mattes):
            for frame, coverage in zip(range(window.start, window.end), mattes):
                yield render_transition_frame(step, window, frame, self._layer_at, yuv=True, matte=coverage,
                                              maps=self.maps)

    def _clip_frame(self, index: Optional[int], frame: int, black: np.ndarray):
        if index is None:
            return black
        stack = self.plan.clips[index].effect_stack
        if stack is not None and stack.effects:
            return self.styled(index, frame, False)
        return self.read(index, frame)

    def __iter__(self):
        plan = self.plan
        black = np.full(self.shape, 128, np.uint8)
        black[: self.height] = 16
        windows = {w.start: (step, w) for step, w in zip(plan.transitions, plan.transition_windows())}
        transition, end = None, 0
        frame = 0
        try:
            for part in self.parts:
                for _ in range(part.frame_count):
                    if frame in windows:
                        step, window = windows[frame]
                        transition, end = self._transition(step, window), window.end
                    yield next(transition) if frame < end else self._clip_frame(part.input_index, frame, black)
                    self.maps.finish_frame()
                    frame += 1
                    if frame == end:
                        transition.close()
        finally:
            self.maps.close()
            if transition is not None:
                transition.close()


def _finished(picture) -> np.ndarray:
    if callable(picture):
        return picture()
    return picture if picture.dtype == np.uint8 else _pack(picture)


def write_effect_frames(
    stream: BinaryIO,
    plan: EditPlan,
    width: int,
    height: int,
    fps: int,
    read_frame: Callable[[int, int], np.ndarray],
) -> int:
    """Write exactly the plan's output frame budget to a raw YUV420P input.

    Args:
        read_frame: Return fitted limited-range uint8 I420 by clip index and absolute output frame, including
            retiming and requested handles.

    Raises:
        ValueError: For inconsistent timing, dimensions or source layout.
    """
    raw_video_input(width, height, fps)
    if plan.transitions and fps != plan.transition_fps:
        raise ValueError("Output fps differs from transition_fps.")
    written = 0
    with closing(iter(_EffectPictures(plan, width, height, fps, read_frame))) as pictures:
        # Packing takes about half of each frame, so it overlaps with preparing the next one.
        for raw in in_order(pictures, _finished, 2):
            if stream.write(raw.tobytes()) != raw.nbytes:
                raise RuntimeError("Incomplete effect frame write.")
            written += 1
    return written


def _duration(path: str) -> float:
    """Check the supported SDR input layout and read the video duration."""
    probe = processes.run(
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


def _crop(frame, framing: Framing, width: int, height: int):
    """Cut the framed area out of the decoded picture on the chroma grid."""
    import av

    unit = min(frame.width / width, frame.height / height) / framing.zoom
    w, h = (max(2, 2 * round(size * unit / 2)) for size in (width, height))
    x, y = (2 * round(min(max(center * size - part / 2, 0), size - part) / 2)
            for center, size, part in ((framing.x, frame.width, w), (framing.y, frame.height, h)))
    raw = frame.reformat(format="yuv420p").to_ndarray()
    luma, chroma = raw[: frame.height], raw[frame.height :].reshape(2, frame.height // 2, frame.width // 2)
    part = np.empty((h * 3 // 2, w), np.uint8)
    part[:h] = luma[y : y + h, x : x + w]
    part[h:].reshape(2, h // 2, w // 2)[:] = chroma[:, y // 2 : (y + h) // 2, x // 2 : (x + w) // 2]
    return av.VideoFrame.from_ndarray(part, format="yuv420p").reformat(width=width, height=height).to_ndarray()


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
) -> Generator[np.ndarray, None, None]:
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
            if clip.framing is None:
                yield _fit(item.frame, width, height)
            else:
                yield _crop(item.frame, clip.framing, width, height)


def _ranges(plan: EditPlan, fps: int):
    """Validate consumed handles before launching the encoder."""
    bounds: dict[int, list[int]] = {}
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
    readers: OrderedDict[int, tuple] = OrderedDict()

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
        processes.popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as process,
    ):
        try:
            pipe: Any = process.stdin
            with pipe as stream:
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
