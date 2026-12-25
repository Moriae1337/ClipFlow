"""Turn playback frames into screen-sized pictures without stalling the window.

`QVideoFrame.toImage` converts every full-size frame on the UI thread, and painting then scales it
again. With several pictures playing that took about half of the UI thread and froze it for up to
two frames. Here the UI thread only copies the frame's YUV planes; colour conversion and downscaling
to the picture's size run on a worker. Each feed converts one frame at a time and keeps only the
newest waiting frame, so a slow moment drops frames instead of building a backlog.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QIcon, QImage
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat

_NV12 = QVideoFrameFormat.PixelFormat.Format_NV12
_I420 = QVideoFrameFormat.PixelFormat.Format_YUV420P


def _planes(frame: QVideoFrame) -> Optional[tuple[np.ndarray, int]]:
    """Copy an NV12 or I420 frame into one stacked array, with the OpenCV conversion code, or None."""
    import cv2

    kind = frame.pixelFormat()
    if kind not in (_NV12, _I420) or not frame.map(QVideoFrame.MapMode.ReadOnly):
        return None
    try:
        width, height = frame.width(), frame.height()
        rows = [np.frombuffer(frame.bits(0), np.uint8).reshape(-1, frame.bytesPerLine(0))[:height, :width]]
        if kind == _NV12:
            rows.append(np.frombuffer(frame.bits(1), np.uint8).reshape(-1, frame.bytesPerLine(1))[:height // 2, :width])
            code = cv2.COLOR_YUV2BGR_NV12
        else:
            # I420 stores two quarter-size planes; stacked, each half-width row pair forms one full row.
            for plane in (1, 2):
                chroma = np.frombuffer(frame.bits(plane), np.uint8).reshape(-1, frame.bytesPerLine(plane))
                rows.append(chroma[:height // 2, :width // 2].reshape(height // 4, width))
            code = cv2.COLOR_YUV2BGR_I420
        return np.vstack(rows), code  # vstack copies, so the frame can be unmapped.
    finally:
        frame.unmap()


def convert(stacked: np.ndarray, code: int, box: tuple[int, int]) -> QImage:
    """Shrink stacked YUV planes to fit `box` (pixels) and convert them to BGR; never enlarges.

    Shrinking first leaves far fewer pixels to convert, which matters at 60 pictures a second.
    """
    import cv2

    height, width = stacked.shape[0] * 2 // 3, stacked.shape[1]
    scale = min(box[0] / width, box[1] / height, 1.0)
    if scale < 0.95:
        # Color planes have half the size, so both sides stay even.
        half = (max(1, round(width * scale / 2)), max(1, round(height * scale / 2)))
        luma, chroma = stacked[:height], stacked[height:]
        if code == cv2.COLOR_YUV2BGR_NV12:
            planes = [chroma.reshape(height // 2, width // 2, 2)]
        else:
            planes = list(chroma.reshape(2, height // 2, width // 2))
        small = [cv2.resize(plane, half, interpolation=cv2.INTER_AREA) for plane in planes]
        width, height = half[0] * 2, half[1] * 2
        luma = cv2.resize(luma, (width, height), interpolation=cv2.INTER_AREA)
        stacked = np.vstack([luma, np.concatenate([plane.reshape(-1) for plane in small]).reshape(-1, width)])
    picture = cv2.cvtColor(stacked, code)
    return QImage(picture.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()


class _Convert(QRunnable):
    def __init__(self, feed: "VideoFeed", stacked: np.ndarray, code: int, box: tuple[int, int]):
        super().__init__()
        self.feed, self.stacked, self.code, self.box = feed, stacked, code, box

    def run(self):
        try:
            image = convert(self.stacked, self.code, self.box)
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
        self.waiting: Optional[tuple[np.ndarray, int]] = None
        self._converted.connect(self._done)
        sink.videoFrameChanged.connect(self._frame)

    def _frame(self, frame: QVideoFrame):
        planes = _planes(QVideoFrame(frame))
        if planes is None:
            self.ready.emit(frame.toImage())  # Other pixel formats: Qt's own conversion.
            return
        if self.busy:
            self.waiting = planes  # Only the newest frame is worth converting next.
            return
        self._start(planes)

    def _start(self, planes: tuple[np.ndarray, int]):
        self.busy = True
        self.pool.start(_Convert(self, planes[0], planes[1], self.box()))

    def _done(self, image: QImage):
        self.busy = False
        if not image.isNull():
            self.ready.emit(image)
        if self.waiting is not None:
            planes, self.waiting = self.waiting, None
            self._start(planes)

    def drop(self):
        """Forget a waiting frame, for example after a seek."""
        self.waiting = None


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
