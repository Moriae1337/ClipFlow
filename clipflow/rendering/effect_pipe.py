"""Stream prepared SDR YUV420P pictures through editable stacks to FFmpeg."""

from typing import BinaryIO, Callable

import cv2
import numpy as np

from clipflow.contracts.plan import EditPlan
from clipflow.rendering.compositor import render_transition_frame
from clipflow.rendering.displace import MapReader
from clipflow.rendering.frame_pipe import raw_video_input
from clipflow.rendering.matte import matte_frames
from clipflow.rendering.stack_cpu import render_stack
from clipflow.rendering.timeline import _timeline_video_parts


def _layer(raw: np.ndarray, width: int, height: int) -> np.ndarray:
    """Replicate chroma and attach opaque alpha without changing YUV code values."""
    image = np.ones((height, width, 4), np.float32)
    image[:, :, 0] = raw[:height]
    for i, plane in enumerate(raw[height:].reshape(2, height // 2, width // 2), 1):
        image[:, :, i] = cv2.resize(plane, (width, height), interpolation=cv2.INTER_NEAREST)
    return image


def _pack(image: np.ndarray) -> np.ndarray:
    """Composite residual transparency over limited-range black and average chroma."""
    h, w = image.shape[:2]
    yuv = image[:, :, :3] + (1 - image[:, :, 3:]) * np.array([16, 128, 128], dtype=np.float32)
    uv = cv2.resize(yuv[:, :, 1:], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    planes = np.vstack((yuv[:, :, 0], uv.transpose(2, 0, 1).reshape(-1, w)))
    return planes.round().clip(0, 255).astype(np.uint8)


def write_effect_frames(
    stream: BinaryIO,
    plan: EditPlan,
    width: int,
    height: int,
    fps: int,
    read_frame: Callable[[int, int], np.ndarray],
) -> int:
    """Write exactly the plan's output frame budget to a raw YUV420P input.

    :param read_frame: Return fitted limited-range uint8 I420 by clip index and
        absolute output frame, including retiming and requested handles.
    :raises ValueError: For inconsistent timing, dimensions or source layout.
    """
    raw_video_input(width, height, fps)
    if plan.transitions and fps != plan.transition_fps:
        raise ValueError("Output fps differs from transition_fps.")
    parts, total = _timeline_video_parts(plan, fps)
    windows = iter(sorted(zip(plan.transitions, plan.transition_windows()), key=lambda pair: pair[1].start))
    active = next(windows, None)
    shape = (height * 3 // 2, width)
    black = np.full(shape, 128, np.uint8)
    black[:height] = 16
    spans = {}
    cursor = 0
    for part in parts:
        if part.input_index is not None:
            spans[part.input_index] = (cursor, part.frame_count)
        cursor += part.frame_count
    if cursor != total:
        raise ValueError("Inconsistent quantized timeline.")

    def read(index: int, position: int) -> np.ndarray:
        raw = read_frame(index, position)
        if not isinstance(raw, np.ndarray) or raw.shape != shape or raw.dtype != np.uint8:
            raise ValueError("Expected fitted uint8 YUV420P picture.")
        return raw

    def prepared(index: int, position: int) -> np.ndarray:
        image = _layer(read(index, position), width, height)
        stack = plan.clips[index].effect_stack
        if stack is None or not stack.effects:
            return image
        start, count = spans[index]
        # Source handles extend the picture, holding clip animation at its endpoint.
        return render_stack(image, stack, min(max(position - start, 0), count - 1), frame_count=count, maps=maps, yuv=True)

    maps = MapReader()
    frame = 0
    reader = None
    try:
        for part in parts:
            index = part.input_index
            for _ in range(part.frame_count):
                if active is not None and frame == active[1].end:
                    if reader is not None:
                        reader.close()
                        reader = None
                    active = next(windows, None)
                if active is not None and active[1].start <= frame:
                    step, window = active
                    if step.track_matte is not None and reader is None:
                        reader = matte_frames(step.track_matte, step.duration_frames, width, height)
                    coverage = next(reader) if reader is not None else None
                    raw = _pack(render_transition_frame(step, window, frame, prepared, yuv=True, matte=coverage, maps=maps))
                elif index is None:
                    raw = black
                elif plan.clips[index].effect_stack is not None:
                    raw = _pack(prepared(index, frame))
                else:
                    raw = read(index, frame)
                if stream.write(raw.tobytes()) != raw.nbytes:
                    raise RuntimeError("Incomplete effect frame write.")
                maps.finish_frame()
                frame += 1
    finally:
        maps.close()
        if reader is not None:
            reader.close()
    return frame
