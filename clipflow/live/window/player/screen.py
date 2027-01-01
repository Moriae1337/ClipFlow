"""The video screen of ClipFlow Live."""

from typing import TYPE_CHECKING, Any, Optional

from PySide6.QtCore import (
    QPointF,
    QRectF,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QSizePolicy,
    QWidget,
)

from clipflow.live.window.ui.style import AMBER, DIM, TEXT, Wallpaper

if TYPE_CHECKING:
    import numpy as np


class Screen(QWidget):
    """Paint playback frames, or a decoded still while stepping, letterboxed on black.

    The wheel zooms toward the cursor, a drag pans a zoomed picture and a double-click fits it again.
    With nothing to fit, a double-click asks for full screen.
    """

    zoomed = Signal(float)
    enlarged = Signal()  # Double-clicked while the whole picture is visible.
    viewed = Signal()  # Zoom or pan changed, so linked pictures can match it.
    clicked = Signal()  # A press and release without a drag.
    tag_clicked = Signal()
    changed = Signal()  # A new picture arrived; a wipe partner repaints.

    def __init__(self) -> None:
        super().__init__()
        # Each frame fills the screen, so its parent need not repaint the wallpaper at video rate.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.frame: Optional[QImage] = None
        self.wallpaper: Optional[Wallpaper] = None
        self.still: Optional[QImage] = None
        self.tag = ""  # Compare mode: the version shown, top left.
        self.counter = ""
        self.note = ""  # For example "ended at 1.04s" on a shorter version.
        self.framed: Optional[str] = None  # Border color in compare mode; None draws no border.
        self.other: Optional["Screen"] = None  # Wipe: the picture shown right of the divider.
        self.other_tag = ""
        self.split = 0.5
        self.splitting = False
        self.tag_rect = QRectF()
        self.pressed: Optional[QPointF] = None
        self.hint = "Click or drop a video here   (Ctrl+O)"
        self.sketch: Any = None  # The SketchPad that paints a note's drawing over the main picture.
        self.zoom = 1.0  # 1 fits the window.
        self.center = QPointF(0.5, 0.5)  # Relative image point shown at the middle of the screen.
        self.drag: Optional[QPointF] = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(120)

    def show_video(self, image: QImage) -> None:
        """Show a decoded frame of the playing video."""
        if self.still is None and not image.isNull():
            self.frame = image
            self.update()
            self.changed.emit()

    def show_still(self, image: Optional[QImage]) -> None:
        """Show an exact frame over the video, or drop it for None."""
        # Releasing a paused frame must not reveal an older picture while the next one decodes.
        if image is not None:
            self.frame = image
        self.still = image
        self.update()
        self.changed.emit()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        image = self.shown_image()
        if image is None:
            if self.wallpaper:
                self.wallpaper.draw(self, painter, dim=False)
            else:
                painter.fillRect(self.rect(), QColor("black"))
            if self.wallpaper and self.wallpaper.image_visible:
                box = painter.fontMetrics().boundingRect(self.hint).adjusted(-12, -8, 12, 8)
                box.moveCenter(self.rect().center())
                painter.fillRect(box, QColor(12, 13, 15, 210))
                painter.setPen(QColor(TEXT))
            else:
                painter.setPen(QColor(DIM))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.hint)
            self._labels(painter)
            return
        painter.fillRect(self.rect(), QColor("black"))
        target = self.target(image)
        # Past 3x the source pixels show as sharp squares, which is what a close look wants.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, target.width() / image.width() < 3)
        other = self.other.shown_image() if self.other is not None else None
        divider = self.width() * self.split
        if other is not None:
            painter.save()
            painter.setClipRect(QRectF(0, 0, divider, self.height()))
        painter.drawImage(target, image)
        if other is not None:
            # Wipe: the partner fills the right side at the same zoom and pan.
            painter.setClipRect(QRectF(divider, 0, self.width() - divider, self.height()))
            painter.drawImage(self.target(other), other)
            painter.restore()
            painter.fillRect(QRectF(divider - 1, 0, 2, self.height()), QColor(TEXT))
            painter.setBrush(QColor(TEXT))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(divider, self.height() / 2), 6, 6)
        if self.sketch is not None:
            self.sketch.paint(painter, target)
        self._labels(painter)

    def _labels(self, painter: QPainter) -> None:
        """Compare mode: version tags, frame counters, an "ended" note and the focus frame."""
        if self.framed:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(QPen(QColor(self.framed), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(1, 1, self.width() - 2, self.height() - 2))
        if not self.tag:
            return
        metrics = painter.fontMetrics()

        def badge(text: str, x: float, right: bool = False) -> QRectF:
            box = QRectF(0, 8, metrics.horizontalAdvance(text) + 16, metrics.height() + 8)
            box.moveLeft(x - box.width() if right else x)
            painter.fillRect(box, QColor(12, 13, 15, 215))
            painter.setPen(QColor(self.framed or TEXT))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
            return box

        self.tag_rect = badge(f"{self.tag}  {self.counter}".strip() + "  \u25be", 10)
        if self.other is not None and self.other_tag:
            badge(self.other_tag, self.width() - 10, right=True)
        if self.note:
            painter.setPen(QColor(AMBER))
            box = QRectF(0, self.height() - metrics.height() - 18, self.width(), metrics.height() + 8)
            painter.fillRect(QRectF(box.center().x() - 90, box.y(), 180, box.height()), QColor(12, 13, 15, 215))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self.note)

    def match_view(self, other: "Screen") -> None:
        """Copy another picture's zoom and pan, without signalling back."""
        if (self.zoom, self.center) != (other.zoom, other.center):
            self.zoom, self.center = other.zoom, QPointF(other.center)
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
            self.update()

    def shown_image(self) -> Optional[QImage]:
        """Return the picture on screen, or None."""
        image = self.still if self.still is not None else self.frame
        return None if image is None or image.isNull() else image

    def target(self, image: QImage) -> QRectF:
        """The picture's rectangle on screen for the current zoom and pan."""
        scale = min(self.width() / image.width(), self.height() / image.height()) * self.zoom
        w, h = image.width() * scale, image.height() * scale
        self.center = QPointF(self._clamp(self.center.x(), w, self.width()),
                              self._clamp(self.center.y(), h, self.height()))
        return QRectF(self.width() / 2 - self.center.x() * w, self.height() / 2 - self.center.y() * h, w, h)

    @staticmethod
    def _clamp(center: float, size: float, view: float) -> float:
        if size <= view:
            return 0.5  # Smaller than the window: keep it centered.
        half = view / 2 / size
        return max(half, min(1 - half, center))

    def set_zoom(self, zoom: float, anchor: Optional[QPointF] = None) -> None:
        """Zoom between 1x and 16x, keeping the image point under `anchor` in place."""
        image = self.shown_image()
        zoom = max(1.0, min(16.0, zoom))
        if image is None or zoom == self.zoom:
            return
        anchor = anchor or QPointF(self.width() / 2, self.height() / 2)
        before = self.target(image)
        spot = QPointF((anchor.x() - before.x()) / before.width(), (anchor.y() - before.y()) / before.height())
        self.zoom = zoom
        after = self.target(image)
        self.center = QPointF(spot.x() - (anchor.x() - self.width() / 2) / after.width(),
                              spot.y() - (anchor.y() - self.height() / 2) / after.height())
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        self.update()
        self.zoomed.emit(self.zoom)
        self.viewed.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = event.angleDelta().y() / 120
        if steps:
            self.set_zoom(self.zoom * 1.25 ** steps, event.position())
        event.accept()

    def _near_split(self, at: QPointF) -> bool:
        return self.other is not None and abs(at.x() - self.width() * self.split) < 10

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed = event.position()
            if self.tag and self.tag_rect.contains(event.position()):
                self.pressed = None
                self.tag_clicked.emit()
            elif self._near_split(event.position()):
                self.splitting = True
            elif self.zoom > 1:
                self.drag = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        image = self.shown_image()
        if self.splitting:
            self.split = max(0.02, min(0.98, event.position().x() / max(1, self.width())))
            self.update()
        elif self.drag is not None and image is not None:
            shown = self.target(image)
            delta = event.position() - self.drag
            self.drag = event.position()
            self.center -= QPointF(delta.x() / shown.width(), delta.y() / shown.height())
            self.update()
            self.viewed.emit()
        elif self.other is not None:
            near = self._near_split(event.position())
            self.setCursor(Qt.CursorShape.SplitHCursor if near else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if (self.pressed is not None and not self.splitting
                and (event.position() - self.pressed).manhattanLength() < 4):
            self.clicked.emit()
        self.pressed, self.splitting = None, False
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.zoom != 1:
            self.reset_zoom()
        elif not self._near_split(event.position()) and not (self.tag and self.tag_rect.contains(event.position())):
            self.enlarged.emit()

    def reset_zoom(self) -> None:
        """Fit the whole picture again."""
        if self.zoom != 1:
            self.zoom, self.center = 1.0, QPointF(0.5, 0.5)
            self.unsetCursor()
            self.update()
            self.zoomed.emit(self.zoom)
            self.viewed.emit()


def picture_box(screen: "Screen") -> tuple[int, int]:
    """The largest picture worth decoding for `screen`: its size in device pixels times its zoom."""
    ratio = screen.devicePixelRatioF() * screen.zoom
    return max(1, int(screen.width() * ratio)), max(1, int(screen.height() * ratio))


def bgr_image(pixels: "np.ndarray") -> QImage:
    """Turn BGR uint8 pixels into a Qt image."""
    height, width = pixels.shape[:2]
    if not pixels.flags.c_contiguous:
        pixels = pixels.copy()
    return QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()
