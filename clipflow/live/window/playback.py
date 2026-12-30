"""Turn playback frames into screen-sized pictures without stalling the window.

`QVideoFrame.toImage` converts every full-size frame on the UI thread, and painting then scales it
again. With several pictures playing that took about half of the UI thread and froze it for up to
two frames. Here the UI thread retains a frame reference; mapping, colour conversion and downscaling
to the picture's size run on a worker. Each feed converts one frame at a time and keeps only the
newest waiting frame, so a slow moment drops frames instead of building a backlog.
"""

from __future__ import annotations

import os
from bisect import bisect_right
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QIcon, QImage
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat

from clipflow.setup.settings import PREVIEW_HEIGHTS

if TYPE_CHECKING:
    import numpy as np

_NV12 = QVideoFrameFormat.PixelFormat.Format_NV12
_I420 = QVideoFrameFormat.PixelFormat.Format_YUV420P


def frame_for(times: list[float], seconds: float) -> int:
    """Find the last frame started by `seconds`, allowing a microsecond of clock rounding."""
    return max(0, bisect_right(times, seconds + 1e-6) - 1)


def _picture(frame: QVideoFrame, box: tuple[int, int]) -> QImage:
    """Read the mapped planes directly while the worker owns a frame reference."""
    import numpy as np

    kind = frame.pixelFormat()
    width, height = frame.width(), frame.height()
    limit = os.getenv("CLIPFLOW_PREVIEW_QUALITY", "")
    limited = limit in PREVIEW_HEIGHTS and min(width, height) > 0
    if limited:
        scale = min(1.0, int(limit) / min(width, height))
        box = min(box[0], round(width * scale)), min(box[1], round(height * scale))
    if (kind not in (_NV12, _I420) or width % 2 or height % 2
            or not frame.map(QVideoFrame.MapMode.ReadOnly)):
        image = frame.toImage()
        if limited and (width > box[0] or height > box[1]):
            from PySide6.QtCore import Qt

            return image.scaled(*box, Qt.AspectRatioMode.KeepAspectRatio)
        return image
    try:
        def plane(i, rows, columns):
            return np.ndarray((rows, columns), np.uint8, buffer=frame.bits(i), strides=(frame.bytesPerLine(i), 1))

        luma = plane(0, height, width)
        if kind == _NV12:
            chroma = [plane(1, height // 2, width).reshape(height // 2, width // 2, 2)]
        else:
            chroma = [plane(i, height // 2, width // 2) for i in (1, 2)]
        return convert(luma, chroma, box)
    finally:
        frame.unmap()


@cache
def _opencv():
    """Load OpenCV on the conversion worker and leave cores for concurrent renders."""
    import cv2

    cv2.setNumThreads(2)
    return cv2


def convert(luma: np.ndarray, chroma: list[np.ndarray], box: tuple[int, int]) -> QImage:
    """Shrink NV12 or I420 planes to fit the screen before converting to opaque BGRA."""
    import numpy as np

    cv2 = _opencv()
    height, width = luma.shape
    scale = min(box[0] / width, box[1] / height)
    if scale < 0.95:
        half = max(1, round(width * scale / 2)), max(1, round(height * scale / 2))

        def shrink(plane, size):
            # Near 4:1, filter pairs before interpolating the remaining fraction.
            if 1 / 4 <= scale <= 1 / 3 and plane.shape[0] % 2 == plane.shape[1] % 2 == 0:
                plane = cv2.resize(plane, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                return cv2.resize(plane, size, interpolation=cv2.INTER_LINEAR)
            return cv2.resize(plane, size, interpolation=cv2.INTER_AREA)

        chroma = [shrink(plane, half) for plane in chroma]
        width, height = half[0] * 2, half[1] * 2
        luma = shrink(luma, (width, height))
    image = QImage(width, height, QImage.Format.Format_RGB32)
    picture = np.ndarray((height, width, 4), np.uint8, buffer=image.bits(), strides=(image.bytesPerLine(), 4, 1))
    # Interleave only the two small I420 chroma planes. Keep the luma buffer in place.
    uv = chroma[0] if len(chroma) == 1 else cv2.merge(chroma)
    cv2.cvtColorTwoPlane(luma, uv, cv2.COLOR_YUV2BGRA_NV12, dst=picture)
    return image


class _Convert(QRunnable):
    def __init__(self, feed: "VideoFeed", frame: QVideoFrame, box: tuple[int, int]):
        super().__init__()
        self.feed, self.frame, self.box = feed, frame, box

    def run(self):
        try:
            image = _picture(self.frame, self.box)
        except Exception:
            image = QImage()
        self.feed._converted.emit(image)


class VideoFeed(QObject):
    """Deliver a video sink's frames as pictures sized for one screen.

    Args:
        box: Returns the largest useful picture size in pixels, for example the screen's size times its zoom.
    """

    ready = Signal(QImage)
    _converted = Signal(QImage)  # Emitted on a worker; queued to this object's thread.

    def __init__(self, sink, box: Callable[[], tuple[int, int]], pool: QThreadPool):
        super().__init__()
        self.box, self.pool = box, pool
        self.busy = False
        self.waiting: Optional[QVideoFrame] = None
        self.discard = False
        self._converted.connect(self._done)
        sink.videoFrameChanged.connect(self._frame)

    def _frame(self, frame: QVideoFrame):
        if not frame.isValid():
            return
        if self.busy:
            self.waiting = QVideoFrame(frame)
            return
        self.busy = True
        self.pool.start(_Convert(self, QVideoFrame(frame), self.box()))

    def _done(self, image: QImage):
        self.busy = False
        discard, self.discard = self.discard, False
        if not discard and not image.isNull():
            self.ready.emit(image)
        if self.waiting is not None:
            frame, self.waiting = self.waiting, None
            self._frame(frame)

    def drop(self):
        """Forget a waiting frame, for example after a seek."""
        self.waiting = None
        self.discard = self.busy


def quiet_ffmpeg() -> None:
    """Silence the FFmpeg copy bundled with Qt, which logs every opened file to the console."""
    import ctypes

    import PySide6

    root = Path(PySide6.__file__).parent
    for library in [*root.glob("avutil-*.dll"), *root.glob("Qt/lib/libavutil*")]:
        try:
            ctypes.CDLL(str(library)).av_log_set_level(-8)  # AV_LOG_QUIET
        except (OSError, AttributeError):
            continue


def app_icon() -> QIcon:
    """Return the ClipFlow icon: a prompt chevron with a cursor, drawn from SVG at every size."""
    return QIcon(str(Path(__file__).with_name("clipflow.svg")))
