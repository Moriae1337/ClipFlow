"""The widgets that the window and its panels share."""

import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QSignalBlocker, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from clipflow.core import processes
from clipflow.live.window.icons import icon
from clipflow.live.window.style import ACCENT, CARD, GREEN, PANEL_STYLE, SOFT, TEXT, Wallpaper


class PlaybackButton(QPushButton):
    """Show the current player state and describe the next action."""

    def __init__(self, idle: str, active: str, actions: tuple[str, str], shortcut: str = "",
                 colors: tuple[str, str] = (SOFT, GREEN)):
        super().__init__()
        self._names = idle, active
        self._actions = actions
        self._shortcut = shortcut
        self.setIconSize(QSize(17, 17))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._active = False
        self.set_colors(*colors)

    def set_colors(self, idle: str, active: str):
        self._icons = icon(self._names[0], normal=idle), icon(self._names[1], normal=active)
        self.set_active(self._active)

    def set_active(self, active: bool) -> None:
        self._active = active
        action = self._actions[active]
        self.setIcon(self._icons[active])
        self.setAccessibleName(action)
        self.setToolTip(f"{action} ({self._shortcut})" if self._shortcut else action)


def label(text: str = "", color: str = TEXT, size: Optional[int] = None, wrap: bool = False) -> QLabel:
    """Return a text label; wrapped text can be selected with the mouse."""
    widget = QLabel(text)
    widget.setStyleSheet(f"color: {color};" + (f" font-size: {size}px;" if size else ""))
    widget.setWordWrap(wrap)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse if wrap else
                                   Qt.TextInteractionFlag.NoTextInteraction)
    return widget


def tag(text: str, color: str = SOFT, background: str = "#23292C") -> QLabel:
    """Return a small text label on a colored background."""
    widget = QLabel(text)
    widget.setStyleSheet(f"background: {background}; color: {color}; padding: 1px 6px; font-size: 11px;")
    return widget


def button(text: str, color: str = TEXT) -> QPushButton:
    """Return a text button with a pointing cursor."""
    widget = QPushButton(text)
    widget.setStyleSheet(f"color: {color};")
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


@lru_cache(256)
def picture(path: str, width: int, height: int) -> QImage:
    """Read a picture cropped to fill a box. Safe on any thread, so a slow read need not hold up the window."""
    image = QImage(path)
    if image.isNull():
        return image
    scaled = image.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                          Qt.TransformationMode.SmoothTransformation)
    return scaled.copy((scaled.width() - width) // 2, (scaled.height() - height) // 2, width, height)


def thumb(path: Optional[str], width: int, height: int) -> QLabel:
    """Return a picture that fills its box, or a "no preview" label."""
    widget = QLabel()
    widget.setFixedSize(width, height)
    widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
    widget.setStyleSheet("background: #050606; color: #464D50; font-size: 11px;")
    image = picture(path, width, height) if path else QImage()
    if image.isNull():
        widget.setText("no preview")
    else:
        widget.setPixmap(QPixmap.fromImage(image))
    return widget


def count(number: int, word: str) -> str:
    """Return a number with its noun, such as "1 shot" or "3 shots"."""
    return f"1 {word}" if number == 1 else f"{number} {word}s"


def amount(size: int) -> str:
    """Word a size in bytes."""
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(1, round(size / 1e6))} MB"


def reveal(path: str) -> None:
    """Show a file in the system file manager."""
    target = Path(path)
    if sys.platform == "win32":
        processes.popen(["explorer.exe", f"/select,{target}"])
    elif sys.platform == "darwin":
        processes.popen(["open", "-R", str(target)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.parent if target.is_file() else target)))


class JumpSlider(QSlider):
    """A horizontal slider that jumps to a click on its groove and keeps dragging from there.

    Qt's default moves one page per click, which playback then overwrites, so a click seemed ignored.
    """

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)

    def follow(self, value: int):
        """Follow playback without interrupting a drag or reporting a user seek."""
        if not self.isSliderDown():
            with QSignalBlocker(self):
                self.setValue(value)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            style = self.style()
            handle = style.subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                          QStyle.SubControl.SC_SliderHandle, self)
            if not handle.contains(event.position().toPoint()):
                groove = style.subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                              QStyle.SubControl.SC_SliderGroove, self)
                span = max(1, groove.width() - handle.width())
                x = round(event.position().x() - groove.x() - handle.width() / 2)
                value = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), x, span, option.upsideDown)
                if self.hasTracking():
                    self.setValue(value)
                    self.sliderMoved.emit(value)
                else:
                    self.setSliderDown(True)
                    self.setSliderPosition(value)
                # The handle is under the cursor now, so the default press starts a drag from here.
        super().mousePressEvent(event)


class Panel(QFrame):
    """A full-size overlay with a title row; Esc closes it."""

    closed = Signal()

    def __init__(self, title: str, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("panel")
        self.wallpaper: Optional[Wallpaper] = None
        self.setStyleSheet(PANEL_STYLE)
        self.setAutoFillBackground(True)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(16, 12, 16, 12)
        self.header = QHBoxLayout()
        self.title = label(title, ACCENT, 16)
        self.header.addWidget(self.title)
        self.layout_.addLayout(self.header)
        self.hide()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.wallpaper:
            with QPainter(self) as painter:
                self.wallpaper.draw(self, painter)

    def open(self):
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()

    @staticmethod
    def _settle():
        """Finish the layout now: wrapped text finds its height in steps, and each step would be painted."""
        for _ in range(4):
            QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.closed.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _Card(QFrame):
    """A list card that keeps its accent color for restyling."""

    def __init__(self, accent: str):
        super().__init__()
        self.accent = accent


def _card_style(frame: _Card, selected: bool) -> None:
    edge = f"border: 1px solid {ACCENT if selected else CARD}; border-left: 3px solid {frame.accent};"
    frame.setStyleSheet(f"QFrame#card {{ background: {CARD}; {edge} }}")


def selectable(widget: QListWidget) -> QListWidget:
    """Outline the card of the current row."""
    def changed(current, previous):
        for item, on in ((previous, False), (current, True)):
            frame = widget.itemWidget(item) if item else None
            if isinstance(frame, _Card):
                _card_style(frame, on)
    widget.currentItemChanged.connect(changed)
    return widget


def card(accent: str) -> tuple[QFrame, QHBoxLayout]:
    """Return a list card with an accent color and the row to fill."""
    frame = _Card(accent)
    frame.setObjectName("card")
    _card_style(frame, False)
    row = QHBoxLayout(frame)
    row.setContentsMargins(8, 6, 10, 6)
    row.setSpacing(10)
    return frame, row
