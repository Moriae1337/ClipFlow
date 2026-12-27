"""Worker-local PyAV decoding on the source presentation clock."""

from __future__ import annotations

from collections.abc import Iterator

import av
import numpy as np


def display_bgr(frame: av.VideoFrame) -> np.ndarray:
    """Return contiguous BGR pixels in display orientation."""
    pixels = frame.to_ndarray(format="bgr24")
    if frame.rotation:
        pixels = np.rot90(pixels, frame.rotation // 90)
    return np.ascontiguousarray(pixels)


class VideoReader:
    """Read frames in presentation order, with timestamps relative to stream start."""

    def __init__(self, path: str, threads: int = 0) -> None:
        self._container: av.container.InputContainer | None = None
        self._frames: Iterator[av.VideoFrame] = iter(())
        self.position: int | None = 0
        self.timestamp = float("nan")
        self._end = 0.0
        self._times: list[int] | None = None
        try:
            self._container = av.open(str(path))
            self._stream = stream = next(
                s for s in self._container.streams.video if not (s.disposition & s.disposition.attached_pic)
            )
            if threads:
                stream.codec_context.thread_count = threads
            self._origin = stream.start_time or 0
            time_base = stream.time_base
            if not time_base:
                raise ValueError("Missing video time base")
            self._time_base = time_base
            self._tick = float(time_base)
            rate = stream.average_rate
            self.fps = float(rate or stream.guessed_rate or stream.base_rate or 0)
            self._ticks_per_frame = 1 / (rate * time_base) if rate and rate == stream.base_rate else None
            self.duration = (
                stream.duration * self._tick
                if stream.duration is not None
                else (self._container.duration or 0) / av.time_base
            )
            self.frame_count = stream.frames or round(self.duration * self.fps)
            self._frames = self._container.decode(stream)
        except (av.FFmpegError, OSError, ValueError, StopIteration):
            self.release()
        except BaseException:
            self.release()
            raise

    @property
    def opened(self) -> bool:
        return self._container is not None

    @property
    def complete(self) -> bool:
        """Check that EOF agrees with the frame count or the last variable-rate interval."""
        if self.position is not None:
            return self.frame_count > 0 and self.position >= self.frame_count
        return self.duration > 0 and self._end >= self.duration - self._tick

    def release(self) -> None:
        """Close the demuxer even when the caller stops mid-stream."""
        self._frames = iter(())
        if self._container is not None:
            self._container.close()
            self._container = None

    def _seek(self, pts: int, position: int | None) -> bool:
        """Seek backward to a keyframe and discard preroll without converting pixels."""
        if self._container is None:
            return False
        self._frames = iter(())
        self.position = None
        try:
            self._container.seek(pts, stream=self._stream, backward=True)
        except (av.FFmpegError, OSError, ValueError):
            return False
        frames = self._container.decode(self._stream)
        self._frames = self._after_preroll(frames, pts)
        self.position = position
        self._end = 0.0
        return True

    @staticmethod
    def _after_preroll(frames: Iterator[av.VideoFrame], pts: int) -> Iterator[av.VideoFrame]:
        for frame in frames:
            if frame.pts is None or frame.pts >= pts:
                yield frame
                yield from frames
                return

    def seek_time(self, seconds: float) -> bool:
        """Seek by source seconds without building a frame index."""
        if self._ticks_per_frame is None and seconds > 0:
            return self._seek(self._origin + round(seconds / self._tick), None)
        return self.seek_frame(round(seconds * self.fps))

    def seek_frame(self, index: int) -> bool:
        """Position the next read at a zero-based presentation frame."""
        if index < 0 or self._container is None:
            return False
        if self.position is not None and 0 <= index - self.position <= 24:
            return all(self.next_frame() is not None for _ in range(index - self.position))
        if not index:
            return self._seek(self._origin, 0)
        if self._ticks_per_frame is not None:
            return self._seek(self._origin + int(index * self._ticks_per_frame), index)
        # Packet order can differ from presentation order for B-frames. Only trust
        # the index when there is one distinct timestamp per declared frame.
        if self._times is None:
            self._times = []
            if self._stream.frames:
                self._frames = iter(())
                self.position = None
                try:
                    self._container.seek(self._origin, stream=self._stream)
                    times = [p.pts for p in self._container.demux(self._stream) if p.pts is not None]
                except (av.FFmpegError, OSError, ValueError):
                    return False
                if len(times) == self._stream.frames == len(set(times)):
                    self._times = sorted(times)
        if self._times:
            return index < len(self._times) and self._seek(self._times[index], index)
        return self._seek(self._origin, 0) and all(self.next_frame() is not None for _ in range(index))

    def next_frame(self) -> av.VideoFrame | None:
        """Advance one frame without allocating a full-size BGR image."""
        frame = next(self._frames, None)
        if frame is not None:
            self.timestamp = (
                float((frame.pts - self._origin) * self._time_base) if frame.pts is not None else float("nan")
            )
            self._end = self.timestamp + frame.duration * self._tick
            if self.position is not None:
                self.position += 1
        return frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next display image, returning a failed read at EOF."""
        frame = self.next_frame()
        return (True, display_bgr(frame)) if frame is not None else (False, None)
