"""Read exact frames and the loudness of a published version."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

if TYPE_CHECKING:
    import numpy as np


def _cuda() -> Any:
    from av.codec.hwaccel import HWAccel

    return HWAccel("cuda", options={"primary_ctx": "1"}, allow_software_fallback=False)


def _wake_nvidia() -> None:
    """Keep the Windows driver loader lock out of Live while a discrete GPU wakes."""
    from clipflow.core import processes

    root = Path(os.environ.get("SystemRoot", ""))
    utility = root / "System32" / "nvidia-smi.exe"
    if not root.is_absolute() or not utility.is_file():
        return
    processes.run([str(utility), "--query-gpu=name", "--format=csv,noheader"],
                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                  timeout=8, check=True, creationflags=processes.HIDDEN)


def _device() -> Any:
    """Hold a primary device reference, without keeping any decoded surfaces alive."""
    import av

    try:
        if sys.platform == "win32":
            import ctypes

            _wake_nvidia()
            driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
            if driver.cuInit(0) != 0:
                return None
        return _cuda().create(av.Codec("h264", "r"))
    except Exception as exc:
        logging.getLogger(__name__).debug("Live using software decoding: %s", exc)
        return None


@lru_cache(maxsize=1)
def warm_cuda() -> Future:
    """Start the driver once off the decoder queue. CPU seeks stay available during startup."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-video")
    task = pool.submit(_device)
    pool.shutdown(wait=False)
    return task


def _cuda_ready() -> bool:
    task = warm_cuda()
    return task.done() and task.result() is not None


def _open_movie(path: Path, *, hwaccel: Any = None, fast: bool = True) -> tuple[Any, Optional[dict]]:
    """Open a warm file or seek directly through a cold snapshot's verified blocks."""
    import av

    from clipflow.live.edits import segments
    from clipflow.live.edits.versions import archived

    # Skip decoding the first IDR during stream discovery only. PyAV opens a fresh decoder for seeking.
    options = {"skip_frame": "all"} if fast and path.suffix.lower() == ".mp4" else {}
    if path.is_file():
        return av.open(str(path), options=options, hwaccel=hwaccel), None
    row = archived(path)
    manifest = segments.archive_path(path.parent, row) / segments.MANIFEST
    source = segments.ArchiveStream(manifest, path.name, row)
    options.update(probesize="32768", analyzeduration="1")
    return av.open(source, format="mp4", options=options, hwaccel=hwaccel), source.timeline


class FrameIndex:
    """Index MP4 presentation timestamps and decode the requested frame from its preceding keyframe."""

    CACHE_BYTES = 48 * 1024 * 1024
    BACK_FRAMES = 11
    SEEK_OVERHEAD = 8  # A short decode is cheaper than flushing and refilling the decoder.

    def __init__(self, path: Path, *, live: bool = False) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self._native_bytes = 0
        self._decoder: Any = None  # The open file, its frames and the index of the last one read.
        self._reformatter: Any = None
        self._hardware = False
        container, timeline = _open_movie(path)
        if not container.streams.video:
            container.close()
            raise ValueError("No video stream.")
        first = container.streams.video[0]
        if not (first.width and first.height and first.average_rate):
            container.close()
            container, timeline = _open_movie(path, fast=False)
        with container as movie:
            stream = movie.streams.video[0]
            origin = stream.start_time or 0
            self.pts: list[int] = []
            self._keys: list[int] = []
            unit = [stream.time_base.numerator, stream.time_base.denominator]
            if timeline and timeline["origin"] == origin and timeline["unit"] == unit:
                self.pts = timeline["pts"]
                self._keys = timeline["keys"]
            else:
                for packet in movie.demux(stream):
                    if packet.pts is not None and packet.pts >= origin:
                        self.pts.append(packet.pts)
                        if packet.is_keyframe:
                            self._keys.append(packet.pts)
            self.pts.sort()
            self._keys.sort()
            if not self.pts or len(set(self.pts)) != len(self.pts):
                raise ValueError("Cannot establish a unique video frame clock.")
            num, den = stream.time_base.numerator, stream.time_base.denominator
            self.times = [(p - origin) * num / den for p in self.pts]
            self.fps = float(stream.average_rate or stream.guessed_rate or 1)
            self.size = stream.width, stream.height
            self._gpu = (live and sys.platform == "win32" and os.getenv("CLIPFLOW_LIVE_GPU") != "0"
                         and path.suffix.lower() == ".mp4" and stream.codec_context.name == "h264"
                         and stream.width * stream.height >= 3840 * 2160)
            self.duration = max(self.times[-1] + 1 / self.fps, float((stream.duration or 0) * stream.time_base))

    @property
    def gpu_candidate(self) -> bool:
        """Whether this Live stream can use the NVIDIA decoder."""
        return self._gpu

    def metadata(self) -> dict:
        """Describe the video: frame count, rate, frame times and length in seconds."""
        fixed = all(abs(t - i / self.fps) < 0.00001 for i, t in enumerate(self.times))
        return dict(count=len(self.times), fps=self.fps, times=None if fixed else self.times, duration=self.duration)

    def _can_continue(self, index: int) -> bool:
        """Avoid decoding a long run when a nearer keyframe is available."""
        if not self._decoder:
            return False
        current = self._decoder[2]
        if current < 0 or index <= current:
            return False
        if index - current <= self.SEEK_OVERHEAD:
            return True
        key = bisect_right(self._keys, self.pts[index]) - 1
        return key >= 0 and self._keys[key] <= self.pts[current + self.SEEK_OVERHEAD]

    def pixels(self, index: int, cancelled: Optional[Callable[[], bool]] = None) -> Any:
        """Decode one BGR frame by presentation timestamp, including reordered B-frames.

        Stepping forward continues the open decoder; frames passed on the way are kept in a
        bounded cache. Return `None` if `cancelled()` interrupts decoding between frames.
        """
        with self._lock:
            try:
                return self._pixels(index, cancelled)
            except Exception as exc:
                if not self._hardware:
                    raise
                logging.getLogger(__name__).warning("Retrying Live seek on CPU: %s", exc)
                self.close()
                self._hardware = self._gpu = False
                self._cache.clear()
                self._bytes = 0
                return self._pixels(index, cancelled)

    def _pixels(self, index: int, cancelled: Optional[Callable[[], bool]]) -> Any:
        import av

        if index not in self._cache:
            if self._can_continue(index):
                try:
                    if not self._decode_to(index, cancelled):
                        return None
                except ValueError:
                    pass  # A broken continuation falls back to a fresh seek.
            if index not in self._cache:
                self._seek(index)
                if not self._decode_to(index, cancelled):
                    return None
        frame, _ = self._cache[index]
        # Protect the next reverse steps even if the decoder is already in an earlier block.
        for previous in range(max(0, index - self.BACK_FRAMES), index):
            if previous in self._cache:
                self._cache.move_to_end(previous)
        self._cache.move_to_end(index)
        if not isinstance(frame, av.VideoFrame):
            return frame
        # Reuse the color conversion context across decoded frames under the same lock.
        if self._reformatter is None:
            self._reformatter = av.video.reformatter.VideoReformatter()
        rotation = getattr(frame, "rotation", 0) % 360
        # Preserve the CPU decoder's planar conversion and rounding for NVDEC output.
        if frame.format.name == "nv12":
            frame = frame.reformat(format="yuv420p")
        pixels = self._reformatter.reformat(frame, format="bgr24").to_ndarray()
        if rotation:
            import numpy as np
            pixels = np.rot90(pixels, int(rotation // 90))
        self._remember(index, pixels, pixels.nbytes)
        return pixels

    def prefetch(self, index: int) -> None:
        """Prepare one forward step only when the decoder is already in position."""
        with self._lock:
            if (not self._decoder or self._decoder[2] != index or index + 1 >= len(self.pts)
                    or index + 1 in self._cache or self.size[0] * self.size[1] * 6 > self.CACHE_BYTES):
                return
            try:
                self._decode_to(index + 1)
                if self._hardware:
                    # Keep the displayed picture and one ready-to-show forward step within the same budget.
                    self._pixels(index + 1, None)
                if index in self._cache:
                    self._cache.move_to_end(index)
            except Exception:
                self.close()  # A real request can retry with a fresh decoder.

    def prefetch_back(self, index: int, cancelled: Callable[[], bool]) -> None:
        """Use idle time between reverse steps to fill the preceding gap in the cache."""
        with self._lock:
            if not self._decoder or not self._native_bytes or index not in self._cache or cancelled():
                return
            available = self.CACHE_BYTES - self._cache[index][1]
            capacity = available // self._native_bytes
            target = index - 1
            while target >= 0 and target in self._cache:
                if index - target >= self.BACK_FRAMES:
                    return
                available -= self._cache[target][1]
                target -= 1
            # Batch seeks, but leave room for the displayed picture and every step up to the gap.
            count = min(self.BACK_FRAMES + 1, available // self._native_bytes)
            if target < 0 or count < min(4, target + 1, max(1, capacity // 2)):
                return
            try:
                if not self._can_continue(target):
                    self._seek(target)
                self._decode_to(target, cancelled, keep=count)
                if index in self._cache:
                    self._cache.move_to_end(index)
            except Exception:
                self.close()

    def release(self) -> None:
        """Keep only the last viewed picture when switching to another version."""
        with self._lock:
            self.close()
            while len(self._cache) > 1:
                self._bytes -= self._cache.popitem(last=False)[1][1]

    def _remember(self, index: int, frame: Any, size: int) -> None:
        self._bytes -= self._cache.pop(index, (None, 0))[1]
        self._cache[index] = frame, size
        self._bytes += size
        while self._bytes > self.CACHE_BYTES and len(self._cache) > 1:
            self._bytes -= self._cache.popitem(last=False)[1][1]

    def _seek(self, index: int) -> None:
        if not self._decoder:
            self._hardware = self._gpu and _cuda_ready()
            movie, _ = _open_movie(self.path, hwaccel=_cuda() if self._hardware else None)
            self._decoder = [movie, None, -1]
            stream = movie.streams.video[0]
            if not self._hardware:
                stream.thread_type = "AUTO"
                stream.thread_count = 8
        movie = self._decoder[0]
        stream = movie.streams.video[0]
        movie.seek(self.pts[index], stream=stream, backward=True)
        self._decoder = [movie, movie.decode(stream), -1]

    def _decode_to(self, index: int, cancelled: Optional[Callable[[], bool]] = None, *,
                   keep: int = BACK_FRAMES + 1) -> bool:
        target = self.pts[index]
        for frame in self._decoder[1]:
            if frame.pts is None:
                continue
            at = bisect_left(self.pts, frame.pts, 0, index + 1)
            if at > index or self.pts[at] != frame.pts:
                break
            self._decoder[2] = at
            # Keep nearby frames in their native format until the viewer actually asks for one.
            if frame.pts == target or (index - at < keep and at not in self._cache):
                self._native_bytes = sum(plane.buffer_size for plane in frame.planes)
                self._remember(at, frame, self._native_bytes)
            if cancelled is not None and cancelled():
                return False
            if frame.pts == target:
                return True
        self.close()
        raise ValueError("Frame could not be decoded.")

    def close(self) -> None:
        """Release the open decoder; cached frames stay."""
        self._reformatter = None
        decoder, self._decoder = getattr(self, "_decoder", None), None
        if decoder:
            decoder[0].close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


STEP = 0.01  # Seconds of sound per loudness value.
_LONGEST = 1200  # Seconds of sound worth drawing.


def decoded(sound: Path) -> Iterator[tuple[np.ndarray, int]]:
    """Yield the first audio stream as (channels, samples) blocks with the sample rate, up to 20 minutes."""
    import av
    import numpy as np

    total = 0
    # Waveform extraction needs no decoded video during MP4 probing.
    options = {"skip_frame": "all"} if sound.suffix.lower() == ".mp4" else {}
    with av.open(str(sound), options=options) as media:
        if not media.streams.audio:
            return
        stream = media.streams.audio[0]
        rate = stream.rate or 44100
        for frame in media.decode(stream):
            data = frame.to_ndarray().astype(np.float32, copy=False)
            if frame.format.is_packed:
                data = data.reshape(-1, len(frame.layout.channels)).T
            yield data, rate
            total += data.shape[-1]
            if total > rate * _LONGEST:
                return


@lru_cache(maxsize=128)
def _measured(path: str, size: int, changed: int) -> np.ndarray:
    import numpy as np

    # Whole seconds align with the 10 ms grid even at rates like 22050 Hz.
    levels, blocks = [], []
    pending = 0
    for data, rate in decoded(Path(path)):
        blocks.append(np.square(data).mean(axis=0))
        pending += data.shape[-1]
        if pending >= rate:
            power = np.concatenate(blocks)
            end = pending - pending % rate
            levels.append(_rms(power[:end], rate))
            blocks = [power[end:]]
            pending -= end
    if pending:
        levels.append(_rms(np.concatenate(blocks), rate))
    if not levels:
        return np.zeros(0, np.float32)
    level = np.concatenate(levels)
    return (level / (float(level.max()) or 1.0)).astype(np.float32)


def _rms(power: np.ndarray, rate: int) -> np.ndarray:
    import numpy as np

    edges = np.arange(0, power.size, STEP * rate).astype(int)
    return np.sqrt(np.add.reduceat(power, edges) / np.diff(np.append(edges, power.size)))


def loudness(sound: Path) -> np.ndarray:
    """Measure RMS every `STEP` seconds as a share of the loudest moment; empty without sound.

    Peaks of a mastered song are all alike, so beats show only in RMS.
    """
    import numpy as np

    try:
        info = sound.stat()
        return _measured(str(sound), info.st_size, info.st_mtime_ns)
    except (OSError, ValueError):
        return np.zeros(0, np.float32)
