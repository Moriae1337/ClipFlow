"""The parts every panel of the Qt player shares, and the help panel, drawn over the video area."""

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QByteArray, QEvent, QObject, QSize, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from clipflow.core import processes
from clipflow.live.window.art import svg as art_svg

GREEN, AMBER, BLUE, RED, DIM, TEXT, SOFT = "#68E09F", "#FFC172", "#9FCBFA", "#FF9678", "#70787B", "#D9DEDF", "#A6B0B4"
FONT = ["Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "monospace"]

MENU = (f"QMenu {{ background: #15191B; border: 1px solid #23292B; color: {TEXT}; }}"
        " QMenu::item:selected { background: #24302A; } QMenu::item:disabled { color: #6C7579; }")

STYLE = f"""
QWidget {{ color: {TEXT}; font-size: 13px; font-family: "Cascadia Mono", Consolas, Menlo, "DejaVu Sans Mono", monospace; }}
QWidget#root {{ background: #0C0D0F; }}
QPushButton {{ background: transparent; border: none; padding: 4px 6px; }}
QPushButton:hover {{ color: white; }}
QPushButton:disabled {{ color: #464D50; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 11px; height: 11px; border: 1px solid {DIM}; background: #0C0D0F; }}
QCheckBox::indicator:checked {{ background: {GREEN}; border-color: {GREEN}; }}
QComboBox {{ background: #15191B; border: 1px solid #23292B; padding: 3px 8px; }}
QComboBox::drop-down {{ border: none; width: 16px; }}
QComboBox QAbstractItemView {{ background: #15191B; border: 1px solid #23292B; selection-background-color: #24302A; }}
QSlider::groove:horizontal {{ height: 2px; background: #3A4144; }}
QSlider::sub-page:horizontal {{ background: {GREEN}; }}
QSlider::handle:horizontal {{ width: 6px; margin: -6px 0; background: {TEXT}; border-radius: 1px; }}
QSlider:disabled {{ color: #464D50; }}
QScrollBar:vertical {{ width: 12px; background: transparent; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3A4144; border-radius: 4px; min-height: 36px; margin: 0 2px; }}
QScrollBar::handle:vertical:hover {{ background: {GREEN}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QLabel#help {{ background: rgba(12, 13, 15, 235); padding: 18px 24px; }}
"""


CARD = "#15181A"

PANEL_STYLE = f"""
QFrame#panel {{ background: #0C0D0F; }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ border: none; padding: 0; margin: 0 0 4px 0; }}
QListWidget::item:selected {{ background: transparent; }}
QLineEdit {{ background: #181B1E; border: 1px solid #464D50; padding: 4px 6px; selection-background-color: #24302A; }}
QLineEdit:focus {{ border-color: {GREEN}; }}
QScrollArea {{ background: transparent; border: none; }}
QLabel#tag {{ background: #23292C; color: {SOFT}; padding: 1px 6px; font-size: 11px; }}
"""

# 24x24 line icons, so every platform shows the same symbols.
ICONS = {
    "play": '<path d="M6,4 L20,12 L6,20 Z" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round"/>',
    "pause": '<path d="M8,5 V19 M16,5 V19" stroke="{c}" stroke-width="3" stroke-linecap="round"/>',
    "sound": '<path d="M3,9 H7 L12,5 V19 L7,15 H3 Z M15.5,9 Q18,12 15.5,15 M18.5,6 Q24,12 18.5,18" '
             'fill="none" stroke="{c}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    "muted": '<path d="M3,9 H7 L12,5 V19 L7,15 H3 Z M16,9.5 l5,5 M21,9.5 l-5,5" '
             'fill="none" stroke="{c}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    "loop": '<path d="M3,12 V10 Q3,6 7,6 H19 M16,3 l3,3 -3,3 M21,12 V14 Q21,18 17,18 H5 M8,15 l-3,3 3,3" '
            'fill="none" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "save": '<path d="M12,3.5 v11 M7.5,10.5 L12,15 l4.5,-4.5 M4,15.5 v4.5 h16 v-4.5" fill="none" stroke="{c}" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    "projects": '<path d="M3,6 h6 l2,2 h10 v11 h-18 z" fill="none" stroke="{c}" stroke-width="1.6" stroke-linejoin="round"/>',
    "settings": '<circle cx="12" cy="12" r="3.2" fill="none" stroke="{c}" stroke-width="1.6"/>'
                '<path d="M12,2.5 v3 M12,18.5 v3 M2.5,12 h3 M18.5,12 h3 M5.3,5.3 l2.1,2.1 M16.6,16.6 l2.1,2.1 '
                'M5.3,18.7 l2.1,-2.1 M16.6,7.4 l2.1,-2.1" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
                '<circle cx="12" cy="12" r="6.6" fill="none" stroke="{c}" stroke-width="1.6"/>',
    "library": '<path d="M4,4 v16 M8,4 v16 M12.5,4 v16 M15,5 l4.5,15" stroke="{c}" stroke-width="1.8" '
               'stroke-linecap="round"/>',
    "help": '<circle cx="12" cy="12" r="9" fill="none" stroke="{c}" stroke-width="1.6"/>'
            '<path d="M9.3,9.5 a2.8,2.8 0 1 1 3.9,2.6 c-0.8,0.4 -1.2,0.9 -1.2,1.9 v0.6" fill="none" stroke="{c}" '
            'stroke-width="1.6" stroke-linecap="round"/><circle cx="12" cy="17.3" r="1.1" fill="{c}"/>',
    "pen": '<path d="M4,20 l1,-4.5 L16,4.5 l3.5,3.5 L8.5,19 z M13.5,7 l3.5,3.5" fill="none" stroke="{c}" '
           'stroke-width="1.7" stroke-linejoin="round"/>',
    "arrow": '<path d="M4.5,19.5 L19,5 M9.5,5 H19 V14.5" fill="none" stroke="{c}" stroke-width="1.8" '
             'stroke-linecap="round" stroke-linejoin="round"/>',
    "fullscreen": '<path d="M4,9 V4 h5 M15,4 h5 v5 M20,15 v5 h-5 M9,20 H4 v-5" fill="none" stroke="{c}" '
                  'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "undo": '<path d="M8.5,4.5 L4,9 l4.5,4.5 M4,9 h10 a5,5 0 0 1 0,10 h-5" fill="none" stroke="{c}" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
}


def _render(document: bytes, size: QSize) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(document))
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return pixmap


def _drawn(body: str) -> QPixmap:
    document = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'.encode()
    return _render(document, QSize(48, 48))


def icon(name: str, lit: Optional[str] = None, *, normal: str = SOFT) -> QIcon:
    """A line icon that brightens on hover and takes the `lit` colour while its button is checked."""
    result = QIcon()
    hover = "#FFFFFF" if normal == SOFT else QColor(normal).lighter(115).name()
    for mode, color in ((QIcon.Mode.Normal, normal), (QIcon.Mode.Active, hover),
                        (QIcon.Mode.Disabled, "#464D50")):
        result.addPixmap(_drawn(ICONS[name].format(c=color)), mode)
        if lit and mode != QIcon.Mode.Disabled:
            result.addPixmap(_drawn(ICONS[name].format(c=lit)), mode, QIcon.State.On)
    return result


class PlaybackButton(QPushButton):
    """Show the current player state and describe the next action."""

    def __init__(self, idle: str, active: str, actions: tuple[str, str], shortcut: str = "",
                 colors: tuple[str, str] = (SOFT, GREEN)):
        super().__init__()
        self._icons = icon(idle, normal=colors[0]), icon(active, normal=colors[1])
        self._actions = actions
        self._shortcut = shortcut
        self.setIconSize(QSize(17, 17))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_active(False)

    def set_active(self, active: bool) -> None:
        action = self._actions[active]
        self.setIcon(self._icons[active])
        self.setAccessibleName(action)
        self.setToolTip(f"{action} ({self._shortcut})" if self._shortcut else action)


def swatch(color: str) -> QIcon:
    """A dot of `color`."""
    return QIcon(_drawn(f'<circle cx="12" cy="12" r="8" fill="{color}" stroke="#A6B0B4" stroke-width="1.6"/>'))


def illustration(key: str, width: int = 240) -> QPixmap:
    """Draw a built-in illustration at a 2:1 ratio."""
    return _render(art_svg(key), QSize(width, width // 2))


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
                self.setValue(value)
                self.sliderMoved.emit(value)
                # The handle is under the cursor now, so the default press starts a drag from here.
        super().mousePressEvent(event)


class Background(QObject):
    """Run jobs serially and deliver only the latest answer per channel on the UI thread."""

    finished = Signal(str, int, object)

    def __init__(self, *, skip_stale: bool = False):
        super().__init__()
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)
        self.finished.connect(self._done)
        self.skip_stale = skip_stale
        self.seq = 0
        self.handlers: dict[str, tuple[int, Callable, Callable]] = {}

    def call(self, channel: str, work: Callable[[], object], then: Callable[[Any], object],
             failed: Callable[[str], None]) -> None:
        self.seq += 1
        seq = self.seq
        self.handlers[channel] = seq, then, failed

        def run():
            # A superseded seek can be skipped. Panel requests may still need to save changes.
            if self.skip_stale and self.handlers.get(channel, (None,))[0] != seq:
                return
            try:
                result = work()
            except Exception as exc:
                result = exc
            self.finished.emit(channel, seq, result)

        self.pool.start(run)

    def _done(self, channel, seq, result):
        current = self.handlers.get(channel)
        if not current or current[0] != seq:
            return
        _, then, failed = self.handlers.pop(channel)
        if isinstance(result, Exception):
            failed(str(result)[:240] or type(result).__name__)
        else:
            then(result)

    def cancel(self, channel: str):
        """Ignore pending answers for this channel."""
        self.handlers.pop(channel, None)

    def close(self, timeout_ms: int = 3000):
        self.handlers.clear()
        self.pool.clear()
        self.pool.waitForDone(timeout_ms)


class Panel(QFrame):
    """A full-size overlay with a title row; Esc closes it."""

    closed = Signal()

    def __init__(self, title: str, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setStyleSheet(PANEL_STYLE)
        self.setAutoFillBackground(True)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(16, 12, 16, 12)
        self.header = QHBoxLayout()
        self.title = label(title, GREEN, 16)
        self.header.addWidget(self.title)
        self.layout_.addLayout(self.header)
        self.hide()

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
    edge = f"border: 1px solid {GREEN}; border-left: 3px solid {frame.accent};" if selected else (
        f"border: 1px solid {CARD}; border-left: 3px solid {frame.accent};")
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


def same_path(first: str, second: str) -> bool:
    """Compare two paths as the system does: C:/a and c:\\a are the same folder on Windows."""
    return os.path.normcase(os.path.normpath(first or ".")) == os.path.normcase(os.path.normpath(second or "."))


class HelpPanel(Panel):
    """Keys grouped by task, as cards in two columns."""

    def __init__(self, parent: QWidget, groups: tuple, note: str):
        super().__init__("help", parent)
        self.header.addStretch(1)
        self.header.addWidget(label("F1 or Esc closes", DIM, 11))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        columns = QHBoxLayout(body)
        columns.setContentsMargins(0, 8, 0, 0)
        columns.setSpacing(12)
        sides = [QVBoxLayout(), QVBoxLayout()]
        for side in sides:
            side.setSpacing(12)
            columns.addLayout(side, 1)
        heights = [0, 0]
        for title, accent, rows in groups:
            card = QFrame()
            card.setObjectName("card")
            card.setStyleSheet(f"QFrame#card {{ background: {CARD}; border-left: 3px solid {accent}; }}")
            lines = QVBoxLayout(card)
            lines.setContentsMargins(14, 10, 14, 12)
            lines.setSpacing(6)
            lines.addWidget(label(title, accent, 11))
            for keys, text in rows:
                row = QHBoxLayout()
                chip = label(keys, TEXT, 12)
                chip.setFixedWidth(128)
                row.addWidget(chip, 0, Qt.AlignmentFlag.AlignTop)
                row.addWidget(label(text, SOFT, 12, wrap=True), 1)
                lines.addLayout(row)
            shortest = heights.index(min(heights))  # Balance the columns by row count.
            sides[shortest].addWidget(card)
            heights[shortest] += len(rows) + 2
        for side in sides:
            side.addStretch(1)
        scroll.setWidget(body)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        body.setStyleSheet("background: transparent;")
        self.layout_.addWidget(scroll, 1)
        footer = label(note, DIM, 11)
        footer.setWordWrap(True)
        self.layout_.addWidget(footer)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def open(self):
        super().open()
        self.setFocus()  # Esc reaches the panel, which has no text field to hold focus.
