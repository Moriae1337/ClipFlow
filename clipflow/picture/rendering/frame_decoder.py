"""Decode exact source frames and pipe packed frames to FFmpeg."""

import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import floor, isfinite
from typing import TYPE_CHECKING, BinaryIO, Callable, Generator, Iterable, cast

from clipflow.core import processes
from clipflow.picture.rendering.frame_timeline import SourceVideoClock

if TYPE_CHECKING:
    from av import VideoFrame


@dataclass(frozen=True)
class DecodedFrame:
    """A decoded frame with its video-relative timestamp in seconds."""

    timestamp: float
    frame: "VideoFrame"


def decode_frames(
    path: str,
    start: float,
    end: float,
    clock: SourceVideoClock,
) -> Generator[DecodedFrame, None, None]:
    """Decode a video-relative interval in presentation order.

    Include the last frame before start and first at or after end when available.
    Times are in seconds. Close the iterator when stopping early.

    Raises:
        ValueError: If the interval or presentation timestamps are invalid.
    """
    if not all(type(t) in (int, float) and isfinite(t) for t in (start, end)) or not 0 <= start < end:
        raise ValueError("Expected finite video times with 0 <= start < end.")

    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Time remapping requires PyAV. Reinstall ClipFlow: uv sync --locked.") from exc

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("Source has no video stream.")
        stream = container.streams.video[0]
        if not stream.time_base or stream.time_base <= 0:
            raise ValueError("Missing or invalid video stream time base.")
        # A keyframe's decode timestamp can precede its presentation timestamp.
        # Back up further if the first presented frame misses the left neighbor.
        offset = Fraction(str(start))
        margin = Fraction(1, 4)
        while True:
            seek_from = max(Fraction(0), offset - margin)
            if start > 0:
                seek_timestamp = floor((clock.start_timestamp + seek_from) / stream.time_base)
                container.seek(seek_timestamp, stream=stream, backward=True)
            frames = container.decode(stream)
            first = next(frames, None)
            if first is not None:
                first_time = _timestamp(first, clock)
                if not seek_from or first_time < start:
                    break
            if not seek_from:
                raise ValueError("No video frames decoded for the requested interval.")
            margin *= 2

        previous = None
        last_time = None
        for frame in chain((first,), frames):
            timestamp = _timestamp(frame, clock)
            if last_time is not None and timestamp <= last_time:
                raise ValueError("Frame timestamps must be finite and strictly increasing.")
            last_time = timestamp
            current = DecodedFrame(timestamp, frame)
            if timestamp < start:
                previous = current
                continue
            if previous is not None:
                yield previous
                previous = None
            yield current
            if timestamp >= end:
                return

        if previous is not None:
            yield previous


def _timestamp(frame: "VideoFrame", clock: SourceVideoClock) -> float:
    """Convert frame PTS to seconds relative to the selected video origin."""
    if frame.pts is None or not frame.time_base or frame.time_base <= 0:
        raise ValueError("Missing or invalid frame timestamp.")
    timestamp = float(frame.pts * frame.time_base - clock.start_timestamp)
    if not isfinite(timestamp):
        raise ValueError("Frame timestamp must be finite.")
    return timestamp


def write_frames(
    stream: BinaryIO,
    frames: Iterable[DecodedFrame],
    width: int,
    height: int,
) -> int:
    """Write packed YUV420P frames to FFmpeg."""
    count = 0

    for item in frames:
        frame = item.frame

        if (frame.width, frame.height) != (width, height):
            raise ValueError("Unexpected frame dimensions.")

        pixels = frame.to_ndarray(format="yuv420p")
        data = pixels.tobytes()

        if stream.write(data) != len(data):
            raise RuntimeError("Incomplete frame write.")

        count += 1

    return count


def raw_video_input(
    width: int,
    height: int,
    fps: int,
) -> list[str]:
    """Build FFmpeg arguments for raw video input."""
    if min(width, height, fps) <= 0 or width % 2 or height % 2:
        raise ValueError("Invalid YUV420P video parameters.")

    return [
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
    ]


def encode_preview(
    cmd: list[str], write: Callable[[BinaryIO], None], *, mapped: bool
) -> subprocess.CompletedProcess:
    """Stream frames to FFmpeg and reap it even if the frame producer fails."""
    # A file drains diagnostics while FFmpeg waits for more frames.
    with (
        tempfile.TemporaryFile() as log,
        processes.popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as process,
    ):
        try:
            with cast(BinaryIO, process.stdin) as stream:
                write(stream)
            code = process.wait()
        except BaseException as exc:
            process.kill()
            process.wait()
            if isinstance(exc, OSError if mapped else BrokenPipeError):
                log.seek(0)
                detail = log.read().decode(errors="replace")
                if mapped:
                    raise RuntimeError(f"Mapped preview failed: {detail.strip() or exc}") from exc
                raise RuntimeError(detail or "Effect pipe closed.") from exc
            raise
        log.seek(0)
        return subprocess.CompletedProcess(cmd, code, stderr=log.read().decode(errors="replace"))
