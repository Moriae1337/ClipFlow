"""Show live revisions in a cross-platform Qt window with sound and exact frame stepping."""

import bisect
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import (
    QEvent,
    QFileSystemWatcher,
    QKeyCombination,
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from clipflow.application import live_activity
from clipflow.application.live_changes import changes_between
from clipflow.application.live_feedback import answered
from clipflow.application.live_media import session_files
from clipflow.application.live_reasons import reasons, steps
from clipflow.interfaces.commands.live_qt_changes import BROAD, CHANGE, ChangePanel
from clipflow.interfaces.commands.live_qt_compare import MAX_PICTURES, Follower
from clipflow.interfaces.commands.live_qt_notes import NotePanel, Rail
from clipflow.interfaces.commands.live_qt_panels import (
    Background,
    HelpPanel,
    LibraryPanel,
    ProjectsPanel,
    icon,
)
from clipflow.interfaces.commands.live_qt_replay import ReplayPanel
from clipflow.interfaces.commands.live_qt_settings import SettingsPanel
from clipflow.interfaces.commands.live_qt_video import VideoFeed
from clipflow.interfaces.commands.live_review import ReviewSession

GREEN, AMBER, BLUE, DIM, TEXT = "#68E09F", "#FFC172", "#9FCBFA", "#70787B", "#D9DEDF"
FONT = ["Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "monospace"]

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
QScrollBar:vertical {{ width: 6px; background: transparent; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3A4144; border-radius: 3px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {GREEN}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QLabel#help {{ background: rgba(12, 13, 15, 235); padding: 18px 24px; }}
"""

_SHIFT, _CTRL = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.ControlModifier
_PLAIN = Qt.KeyboardModifier.NoModifier
# Letter, digit and punctuation keys go through QShortcut: Qt's shortcut map also matches them by the
# key's place on the keyboard (the system's own ASCII layout on macOS, the virtual key on Windows, the
# Latin group on Linux), so they work on Ukrainian, Greek, Hebrew, AZERTY or any other layout.
# (key, modifiers, auto-repeat, works while a panel is open)
SHORTCUTS = (
    (Qt.Key.Key_P, _CTRL, False, True), (Qt.Key.Key_Comma, _CTRL, False, True),
    (Qt.Key.Key_L, _CTRL, False, True), (Qt.Key.Key_T, _CTRL, False, True),
    (Qt.Key.Key_H, _PLAIN, False, True), (Qt.Key.Key_Question, _PLAIN, False, True),
    (Qt.Key.Key_O, _CTRL, False, False), (Qt.Key.Key_G, _PLAIN, False, False),
    (Qt.Key.Key_C, _PLAIN, False, False),
    (Qt.Key.Key_C, _SHIFT, False, False), (Qt.Key.Key_W, _PLAIN, False, False),
    (Qt.Key.Key_M, _PLAIN, False, False), (Qt.Key.Key_N, _PLAIN, False, False),
    (Qt.Key.Key_D, _PLAIN, False, False), (Qt.Key.Key_R, _PLAIN, False, False),
    (Qt.Key.Key_L, _PLAIN, False, False), (Qt.Key.Key_BracketLeft, _PLAIN, False, False),
    (Qt.Key.Key_BracketRight, _PLAIN, False, False), (Qt.Key.Key_Plus, _PLAIN, True, False),
    (Qt.Key.Key_Equal, _PLAIN, True, False), (Qt.Key.Key_Minus, _PLAIN, True, False),
    (Qt.Key.Key_0, _PLAIN, False, False), (Qt.Key.Key_1, _PLAIN, False, False),
    (Qt.Key.Key_2, _PLAIN, False, False), (Qt.Key.Key_3, _PLAIN, False, False),
    (Qt.Key.Key_4, _PLAIN, False, False),
)
SHIFT_SHARE = 0.05  # Shift+Left/Right step, as a share of the clip length.
KEYS = (
    ("PLAYBACK", GREEN, (
        ("Space", "play / pause"),
        ("Home  End", "first / last frame"),
        ("<-  ->", "one frame"),
        ("Shift + <-  ->", "5% of the clip"),
        ("Ctrl + <-  ->", "one second"),
        ("Alt + <-  ->", "previous / next cut"),
        ("Wheel  + -", "zoom at the cursor; drag to look around"),
        ("0  double-click", "fit the picture to the window"),
    )),
    ("NOTES", BLUE, (
        ("M", "comment on this frame or the [ ] range"),
        ("[  ]", "set In / Out"),
        ("L", "loop the range"),
        ("Esc", "clear the range"),
        ("N", "list notes: compare, open original, resolve"),
        ("Up  Down", "previous / next note"),
    )),
    ("VERSIONS", AMBER, (
        ("Tab", "next version at the same moment, round"),
        ("Shift + Tab", "previous version, round"),
        ("PgUp  PgDn", "previous / next version"),
        ("Ctrl + O", "open a video as a new V00, or drop a file"),
    )),
    ("COMPARE", BLUE, (
        ("C", "compare with the previous version, side by side"),
        ("Shift + C", "add one more version, up to four"),
        ("W", "wipe: one picture split by a line you drag"),
        ("1 - 4  click", "focus a picture: its sound, Tab and notes"),
        ("click V..", "pick, add or close a version"),
        ("D", "what changed since the previous version"),
    )),
    ("WINDOWS", "#C9A0FF", (
        ("Ctrl + P", "projects and earlier sessions"),
        ("Ctrl + ,", "settings: folders, models, tools"),
        ("Ctrl + L", "library: effects, sounds, overlays, scenes"),
        ("Ctrl + T", "keep the player on top"),
        ("F1  ?", "this help"),
    )),
    ("AGENT", AMBER, (
        ("G", "follow the agent's position"),
        ("click ▲", "go to the agent's position"),
        ("R", "replay the agent's decisions across versions"),
        ("←  →", "while replaying: previous / next decision"),
    )),
)
HELP_NOTE = ("Notes stay on this computer. The agent reads them at its next review and may reply. "
             "Only you resolve a note.")


def clock_text(seconds: float) -> str:
    """Format seconds as mm:ss.ff with hundredths."""
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


class _Done(QObject):
    finished = Signal(int, object)


class _Job(QRunnable):
    """Run one blocking call off the UI thread; stale jobs skip their work."""

    def __init__(self, seq: int, current: Callable[[], int], work: Callable[[], object], done: _Done):
        super().__init__()
        self.seq, self.current, self.work, self.done = seq, current, work, done

    def run(self):
        if self.seq != self.current():
            return
        try:
            result = self.work()
        except Exception as exc:  # Reported in the window; a bad file must not stop the player.
            result = exc
        self.done.finished.emit(self.seq, result)


class UpwardComboBox(QComboBox):
    """A combo box whose list always opens above it; the player's bar sits at the window bottom."""

    def showPopup(self):
        super().showPopup()
        popup = self.view().window()
        top = self.mapToGlobal(QPoint(0, 0)).y() - popup.height()
        screen = self.screen().availableGeometry()
        popup.move(popup.x(), max(screen.top(), top))


class Screen(QWidget):
    """Paint playback frames, or a decoded still while stepping, letterboxed on black.

    The wheel zooms toward the cursor, a drag pans a zoomed picture and a double-click fits it again.
    """

    zoomed = Signal(float)
    viewed = Signal()  # Zoom or pan changed, so linked pictures can match it.
    clicked = Signal()  # A press and release without a drag.
    tag_clicked = Signal()
    changed = Signal()  # A new picture arrived; a wipe partner repaints.

    def __init__(self):
        super().__init__()
        self.frame: Optional[QImage] = None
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
        self.hint = "waiting for first render..."
        self.point: Optional[tuple[float, float]] = None  # The agent's relative image point, on its frame.
        self.zoom = 1.0  # 1 fits the window.
        self.center = QPointF(0.5, 0.5)  # Relative image point shown at the middle of the screen.
        self.drag: Optional[QPointF] = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(120)

    def show_video(self, image: QImage):
        if self.still is None and not image.isNull():
            self.frame = image
            self.update()
            self.changed.emit()

    def show_still(self, image: Optional[QImage]):
        self.still = image
        self.update()
        self.changed.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("black"))
        image = self.still if self.still is not None else self.frame
        if image is None or image.isNull():
            painter.setPen(QColor(DIM))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.hint)
            self._labels(painter)
            return
        target = self.target(image)
        w, h = target.width(), target.height()
        # Past 3x the source pixels show as sharp squares, which is what a close look wants.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, w / image.width() < 3)
        other = self.other._image() if self.other is not None else None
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
        if self.point:
            x, y = target.x() + self.point[0] * w, target.y() + self.point[1] * h
            shape = [(0, 0), (1, 21), (7, 15), (12, 24), (16, 22), (11, 13), (20, 13)]
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#111111"), 1.5))
            painter.setBrush(QColor(AMBER))
            painter.drawPolygon(QPolygonF([QPointF(x + dx, y + dy) for dx, dy in shape]))
        self._labels(painter)

    def _labels(self, painter: QPainter):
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

    def match_view(self, other: "Screen"):
        """Copy another picture's zoom and pan, without signalling back."""
        if (self.zoom, self.center) != (other.zoom, other.center):
            self.zoom, self.center = other.zoom, QPointF(other.center)
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
            self.update()

    def _image(self) -> Optional[QImage]:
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

    def set_zoom(self, zoom: float, anchor: Optional[QPointF] = None):
        """Zoom between 1x and 16x, keeping the image point under ``anchor`` in place."""
        image = self._image()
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

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if steps:
            self.set_zoom(self.zoom * 1.25 ** steps, event.position())
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed = event.position()
            if self.tag and self.tag_rect.contains(event.position()):
                self.pressed = None
                self.tag_clicked.emit()
            elif self.other is not None and abs(event.position().x() - self.width() * self.split) < 10:
                self.splitting = True
            elif self.zoom > 1:
                self.drag = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        image = self._image()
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
            near = abs(event.position().x() - self.width() * self.split) < 10
            self.setCursor(Qt.CursorShape.SplitHCursor if near else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if (self.pressed is not None and not self.splitting
                and (event.position() - self.pressed).manhattanLength() < 4):
            self.clicked.emit()
        self.pressed, self.splitting = None, False
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.reset_zoom()

    def reset_zoom(self):
        if self.zoom != 1:
            self.zoom, self.center = 1.0, QPointF(0.5, 0.5)
            self.unsetCursor()
            self.update()
            self.zoomed.emit(self.zoom)
            self.viewed.emit()


_latin_layouts: dict[str, Optional[int]] = {}


def _typed(vk: int, scan: int, shift: bool, hkl: int) -> str:
    """The text Windows layout ``hkl`` types for a key, without touching the keyboard's dead-key state."""
    import ctypes

    user = ctypes.windll.user32
    user.ToUnicodeEx.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int,
                                 ctypes.c_uint, ctypes.c_void_p]
    state = (ctypes.c_ubyte * 256)()
    if shift:
        state[0x10] = 0x80  # VK_SHIFT
    text = ctypes.create_unicode_buffer(4)
    return text.value[:1] if user.ToUnicodeEx(vk, scan, state, text, 4, 4, hkl) == 1 else ""


def _latin_layout() -> Optional[int]:
    """The first installed Windows keyboard layout whose A key types "a", or None."""
    if "hkl" not in _latin_layouts:
        import ctypes

        user = ctypes.windll.user32
        count = user.GetKeyboardLayoutList(0, None)
        layouts = (ctypes.c_void_p * count)()
        user.GetKeyboardLayoutList(count, layouts)
        _latin_layouts["hkl"] = next((hkl for hkl in layouts if _typed(0x41, 0x1E, False, hkl) == "a"), None)
    return _latin_layouts["hkl"]


def latin_key(event) -> Optional[int]:
    """On Windows, the key this physical key gives in the user's Latin layout, or None.

    Qt's shortcuts already find letters and digits on any layout; this covers punctuation such as
    [ ] and the comma, whose keys type letters on Cyrillic and other layouts. Windows itself does the
    lookup in a layout the user has installed, so no layout is hard-coded here.
    """
    if sys.platform != "win32" or not event.nativeVirtualKey():
        return None
    hkl = _latin_layout()
    if hkl is None:
        return None
    shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
    char = _typed(event.nativeVirtualKey(), event.nativeScanCode(), shift, hkl)
    if not (" " < char < "\x7f"):
        return None
    sequence = QKeySequence(char)
    return sequence[0].key() if sequence.count() else None


def picture_box(screen: "Screen") -> tuple[int, int]:
    """The largest picture worth decoding for ``screen``: its size in device pixels times its zoom."""
    ratio = screen.devicePixelRatioF() * screen.zoom
    return max(1, int(screen.width() * ratio)), max(1, int(screen.height() * ratio))


def _bgr_image(pixels) -> QImage:
    height, width = pixels.shape[:2]
    return QImage(pixels.tobytes(), width, height, 3 * width, QImage.Format.Format_BGR888).copy()


def _label(text: str = "", color: str = TEXT) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {color};")
    return label


class LiveWindow(QWidget):
    """Follow one live folder: newest revisions, the session line and the agent's last marker."""

    def __init__(self, folder: Path, tmp: Path, base: Optional[Path] = None, poll_ms: int = 700):
        super().__init__()
        self.session = ReviewSession(folder, tmp, base=base)
        self.session.player = "qt"
        self.items: list[dict] = []
        self.current: Optional[dict] = None
        self.meta: Optional[dict] = None
        self.frame = 0
        self.settling: Optional[int] = None
        self.opening: Optional[tuple[int, bool]] = None  # (ms, playing) to apply once a new file has loaded.
        self.loading = False
        self.stepping: Optional[int] = None  # A frame being decoded; playback position must not override it.
        self.seq = 0
        self.at = 0.0  # Kept across versions so a new render opens at the same moment.
        self.marker_seen = 0.0
        self.cue: Optional[dict] = None
        self.range: list[Optional[int]] = [None, None]  # In/Out frames.
        self.looping = False
        self.note_rows: list[dict] = []
        self.notes_stamp = None
        self.note_target = None
        self.carry: Optional[tuple[float, float, bool]] = None  # Range and loop carried to another version.
        self.jump_at: Optional[float] = None
        self.compare_id: Optional[int] = None
        self.followers: list[Follower] = []  # Compare mode: the other pictures, left to right.
        self.order: list[Screen] = []  # Every picture in reading order; the main screen is one of them.
        self.wiping = False
        self.loops = QTimer()
        self.loops.setInterval(15)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)  # One decoder at a time; newer requests make older ones skip.
        self.done = _Done()
        self.done.finished.connect(self._finished)
        self.pending: dict[int, tuple[str, Callable[[object], None]]] = {}
        self.channels: dict[str, int] = {}

        self.setObjectName("root")
        self.setWindowIcon(app_icon())
        self.setWindowTitle("ClipFlow")
        self.setStyleSheet(STYLE)
        font = QFont()
        font.setFamilies(FONT)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(font)
        self.resize(1100, 720)
        self._build()

        self.media = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.5)
        self.media.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.media.setVideoSink(self.sink)
        self.video_pool = QThreadPool()
        self.video_pool.setMaxThreadCount(4)  # One conversion per picture at a time.
        self.feed = VideoFeed(self.sink, lambda: picture_box(self.screen), self.video_pool)
        self.feed.ready.connect(self.screen.show_video)
        self.media.positionChanged.connect(self._position)
        self.media.durationChanged.connect(self._duration)
        self.media.playbackStateChanged.connect(self._state)
        self.media.mediaStatusChanged.connect(self._status)
        self.media.errorOccurred.connect(self._failed)

        self.watcher = QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(lambda _: self.refresh())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(poll_ms)  # Watchers miss some network and rename events; polling is the fallback.
        self.loops.timeout.connect(self._loop_tick)
        self.shortcuts: list[tuple[QShortcut, bool]] = []
        for key, mods, repeat, always in SHORTCUTS:
            shortcut = QShortcut(QKeySequence(QKeyCombination(mods, key)), self)
            shortcut.setAutoRepeat(repeat)
            shortcut.activated.connect(lambda k=key, m=mods: self.handle_key(k, m))
            self.shortcuts.append((shortcut, always))
        for widget in [w for kind in (QPushButton, QCheckBox, QComboBox, QSlider) for w in self.findChildren(kind)]:
            if not any(panel.isAncestorOf(widget) for panel in self.panels.values()):
                widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Keys stay with the player.
        self.refresh()

    # Layout -------------------------------------------------------------------------------

    def _build(self):
        top = QHBoxLayout()
        top.setContentsMargins(12, 4, 12, 4)
        top.addWidget(_label("> clipflow", GREEN))
        self.status = _label("", DIM)
        top.addWidget(self.status, 1)
        self.latest = QCheckBox("latest")
        self.latest.setChecked(True)
        self.latest.setToolTip("Follow new renders")
        self.latest.toggled.connect(lambda on: on and self.select_latest())
        self.track = QCheckBox("track")
        self.track.setStyleSheet(f"color: {AMBER};")
        self.track.setToolTip("Follow each agent marker (G)")
        self.notes = QPushButton("notes 0")
        self.notes.setToolTip("Review comments (N)")
        self.notes.clicked.connect(self.toggle_notes)
        self.buttons = {}
        for name, tip in (("projects", "Projects and sessions (Ctrl+P)"),
                          ("settings", "Settings: folders, models and tools (Ctrl+,)"),
                          ("library", "Library: effects, sounds, overlays, sources, scenes (Ctrl+L)"),
                          ("help", "Keys and help (F1)")):
            widget = QPushButton()
            widget.setIcon(icon(name))
            widget.setIconSize(QSize(17, 17))
            widget.setToolTip(tip)
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
            self.buttons[name] = widget
        top.addWidget(self.latest)
        top.addSpacing(10)
        top.addWidget(self.track)
        top.addSpacing(10)
        top.addWidget(self.notes)
        upscale = QPushButton("Upscale")
        upscale.setToolTip("Compare enhancement models or export a larger copy")
        upscale.clicked.connect(self._upscale)
        top.addWidget(upscale)
        for widget in self.buttons.values():
            top.addWidget(widget)

        self.screen = Screen()
        self.screen.zoomed.connect(lambda zoom: self.show_message(
            f"Zoom {zoom:.0%}. Drag to look around, 0 fits." if zoom > 1 else "Fit to window."))
        self._wire_screen(self.screen)
        # The stage holds one picture, or several in compare mode; panels cover all of it.
        self.stage = QWidget()
        self.stage.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.grid = QGridLayout(self.stage)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        self.grid.addWidget(self.screen, 0, 0)
        self.order = [self.screen]
        self.background = Background()
        self.panels = dict(
            projects=ProjectsPanel(self.stage, self.session, self.background, self._switched),
            settings=SettingsPanel(self.stage, self.session, self.background),
            library=LibraryPanel(self.stage, self.session, self.background),
            help=HelpPanel(self.stage, KEYS, HELP_NOTE),
        )
        self.help = self.panels["help"]
        self.panels["settings"].notify = self.show_message
        for name, panel in self.panels.items():
            self.buttons[name].clicked.connect(lambda _=False, key=name: self.toggle_panel(key))
            panel.closed.connect(self.setFocus)
            panel.closed.connect(self._mark_open)

        self.task = _label("", AMBER)
        self.task.setContentsMargins(12, 6, 12, 0)
        self.note_panel = NotePanel()
        self.note_panel.save.connect(self.save_comment)
        self.note_panel.decide.connect(self.decide)
        self.note_panel.original.connect(self.open_original)
        self.note_panel.compare.connect(self.compare_note)
        self.note_panel.dismissed.connect(self.close_notes)
        self.replay_panel = ReplayPanel()
        self.replay_panel.moved.connect(self.replay_move)
        self.replay_panel.picked.connect(self._replay_time)
        self.replay_panel.dismissed.connect(self.toggle_replay)
        self.replay_steps: list[dict] = []
        self.replay_index = 0
        self.change_panel = ChangePanel()
        self.change_panel.picked.connect(self._change_picked)
        self.change_panel.dismissed.connect(self.toggle_changes)
        self.change_rows: Optional[list] = None
        self.answered_in: dict[str, str] = {}  # Note id -> the revision whose publish answered it.
        self.seek = Rail()
        self.seek.setEnabled(False)
        self.seek.sliderMoved.connect(self._scrub)
        self.seek.to_agent.connect(self.go_to_time)
        self.seek.setContentsMargins(12, 0, 12, 0)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(12, 0, 12, 8)
        self.play = QPushButton("play")
        self.play.setStyleSheet(f"color: {GREEN};")
        self.play.clicked.connect(self.toggle_play)
        self.restart = QPushButton("|<")
        self.restart.setToolTip("Play from the beginning (Home)")
        self.restart.clicked.connect(self.restart_play)
        self.clock = _label("00:00.00", DIM)
        self.counter = _label("F0/0", DIM)
        self.rate = _label("", DIM)
        self.versions = UpwardComboBox()
        self.versions.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.versions.activated.connect(self._picked)
        self.compare = QPushButton("compare")
        self.compare.setToolTip("Several versions side by side (C)")
        self.compare.clicked.connect(self.toggle_compare)
        self.changes_button = QPushButton("changes")
        self.changes_button.setToolTip("What changed since the previous version (D)")
        self.changes_button.clicked.connect(self.toggle_changes)
        self.loop = QPushButton("loop")
        self.loop.setToolTip("Loop the [ ] range (L)")
        self.loop.clicked.connect(self.toggle_loop)
        self.mark = QPushButton("note")
        self.mark.setStyleSheet(f"color: {BLUE};")
        self.mark.setToolTip("Comment on this frame or range (M)")
        self.mark.clicked.connect(self.write_note)
        self.mute = QPushButton("mute")
        self.mute.clicked.connect(self.toggle_mute)
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(50)
        self.volume.setFixedWidth(80)
        self.volume.valueChanged.connect(lambda v: self.audio.setVolume(v / 100))
        for widget in (self.play, self.restart, self.clock, self.counter, self.rate):
            bottom.addWidget(widget)
        bottom.addWidget(self.versions, 1)
        bottom.addWidget(self.compare)
        bottom.addWidget(self.changes_button)
        for widget in (self.mute, self.volume, self.loop, self.mark):
            bottom.addWidget(widget)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        root.addLayout(top)
        root.addWidget(self.stage, 1)
        root.addWidget(self.note_panel)
        root.addWidget(self.change_panel)
        root.addWidget(self.replay_panel)
        root.addWidget(self.task)
        seek_row = QHBoxLayout()
        seek_row.setContentsMargins(12, 0, 12, 0)
        seek_row.addWidget(self.seek)
        root.addLayout(seek_row)
        root.addLayout(bottom)

    def resizeEvent(self, event):
        if event is not None:
            super().resizeEvent(event)
        for panel in self.panels.values():
            if not panel.isHidden():
                panel.setGeometry(self.stage.rect())

    # Background work ----------------------------------------------------------------------

    def _run(self, channel: str, work: Callable[[], object], then: Callable[[object], None]) -> None:
        """Queue work; within a channel only the newest request runs and answers."""
        self.seq += 1
        self.channels[channel] = seq = self.seq
        self.pending[seq] = (channel, then)
        self.pool.start(_Job(seq, lambda: self.channels[channel], work, self.done))

    def _finished(self, seq: int, result: object):
        channel, then = self.pending.pop(seq, (None, None))
        if then is None or self.channels.get(channel) != seq:
            return
        if isinstance(result, Exception):
            if channel == "frame":
                self.stepping = None
            self.show_message(str(result)[:200] or type(result).__name__)
            return
        then(result)

    # Revisions ----------------------------------------------------------------------------

    def refresh(self):
        """Reread revisions, the session line and the current marker. Cheap enough to poll."""
        folder = self.session.folder
        if folder.is_dir() and str(folder) not in self.watcher.directories():
            self.watcher.addPath(str(folder))
        try:
            files = session_files(folder) if folder.is_dir() else {}
        except (OSError, ValueError):
            files = {}
        ids = list(files)
        if ids != [item["id"] for item in self.items]:
            self.items = [dict(id=key, path=path, name=path.stem.rsplit("-tmp", 1)[0]) for key, path in files.items()]
            self.versions.clear()
            for index, item in enumerate(self.items):
                self.versions.addItem(f"V{index:02d}  -  {item['name']}")
            if not self.items:
                self._clear()
            elif self.latest.isChecked() or self.current is None or self.current["id"] not in files:
                self.select_latest()
            else:
                self.versions.setCurrentIndex(ids.index(self.current["id"]))
        self._read_session(folder)
        self._read_marker()
        self._sync_notes()

    def _notes(self, notes: list, select: Optional[int] = None):
        self.note_rows = notes
        waiting = sum(1 for note in notes if note.get("status") != "resolved")
        self.notes.setText(f"notes {waiting}")
        self.notes.setStyleSheet(f"color: {TEXT if waiting else '#464D50'};")
        self.note_panel.current_revision = self.current and self.current["id"]
        versions = {item["id"]: index for index, item in enumerate(self.items)}
        self.note_panel.update_notes(notes, versions, select)
        self._show_answers()
        self._draw_rail()

    def _sync_notes(self):
        """Reload notes when the store changes, for example after an agent reply."""
        if not self.meta or self.current is None:
            return
        try:
            stamp = (self.session.folder / ".feedback.sqlite3").stat().st_mtime_ns
        except OSError:
            stamp = None
        if stamp == self.notes_stamp:
            return
        self.notes_stamp = stamp
        revision = self.current["id"]
        self.background.call("notes", lambda: self.session.execute(dict(action="notes", revision=revision)),
                             lambda result: self._notes(result["notes"]), self.show_message)
        folder = self.session.folder
        self._run("answered", lambda: answered(folder), self._answered)

    def _answered(self, found: dict):
        self.answered_in = found
        self._show_answers()
        if self.change_panel.answers:
            self.changes_button.setStyleSheet(f"color: {CHANGE};")

    def note_frame(self, note: dict) -> Optional[int]:
        if self.current and note["revision"] == self.current["id"]:
            return note["frame"]
        if note.get("suggestion"):
            return note["suggestion"]["frame"]
        return None

    def _draw_rail(self):
        times = self._times()
        rail = self.seek
        rail.duration = (self.meta or {}).get("duration") or 0.0
        rail.notes = [(times[f], note["status"]) for note in self.note_rows
                      if (f := self.note_frame(note)) is not None and 0 <= f < len(times)]
        rail.range = tuple(times[f] if f is not None and f < len(times) else None for f in self.range)
        rail.agent = self.cue["seconds"] if self.cue and 0 <= self.cue["seconds"] < rail.duration else None
        shown = not self.change_panel.isHidden() and self.change_rows
        rail.changes = [(c["start"], c["end"], c["area"] in BROAD) for c in self.change_rows] if shown else []
        rail.update()

    def _clear(self):
        self.current = self.meta = None
        self.media.stop()
        self.media.setSource(QUrl())
        self.screen.frame = None
        self.screen.show_still(None)
        self.seek.setEnabled(False)
        self.counter.setText("F0/0")
        self.clear_range()
        self._notes([])
        self.status.setText("Waiting for renders")

    def select_latest(self):
        if self.items:
            self.select(len(self.items) - 1)

    def select(self, index: int, at: Optional[float] = None):
        """Show version ``index`` at ``at`` seconds, or at the current moment."""
        item = self.items[index]
        self.versions.setCurrentIndex(index)
        if self.current and self.current["id"] == item["id"]:
            if at is not None:
                self.go_to_time(at)
            return
        if self.opening is not None:
            pass  # The previous version has not opened yet: keep the moment it was opened at.
        elif self.current and self.meta:
            # Paused or stepped, the moment is the shown frame's own time, so the next version lands on it exactly.
            times = self._times()
            frame = max(0, min(len(times) - 1, self.frame))
            shown = times[frame] if times and not self._playing() else self.media.position() / 1000
            # A shorter version clamps the moment to its last frame. Unless the user moved since, keep the
            # moment they were at, so passing through a short version does not lose it.
            end = self._times()[-1] if self._times() else 0.0
            if not (self.at > end and abs(shown - end) < 0.1):
                self.at = shown
        if at is not None:
            self.at = at
        paused = not self._playing()
        self.jump_at = self.at if paused and (self.current or at is not None) else None
        if self.note_panel.writing:
            self.close_notes()
        self.clear_range(keep_carry=True)
        playing = self._playing()
        self.current, self.meta, self.cue, self.stepping = item, None, None, None
        self.notes_stamp = None
        self.screen.show_still(None)
        self.screen.hint = "loading..."
        self._settle(int(self.at * 1000) if self.at > 0 else None)
        if not self.seek.isSliderDown():
            # The rail goes to the new moment at once, not after the version has opened.
            self.seek.blockSignals(True)
            self.seek.setValue(int(self.at * 1000))
            self.seek.blockSignals(False)
        # A seek or play() sent before the file has opened can be dropped, and playback then starts near 0;
        # _status repeats both once the media reports it is loaded.
        self.opening, self.loading = (int(self.at * 1000), playing), False
        self.media.setSource(QUrl.fromLocalFile(str(item["path"])))
        self.media.setPosition(int(self.at * 1000))
        if not playing:
            self.media.pause()  # Paused media still shows its first decoded frame.
        try:
            item["marker"] = self.session.folder / f".agent-{live_activity.revision_key(item['path'])}.json"
        except OSError:
            item["marker"] = None
        revision = item["id"]
        self._run("load", lambda: self.session.execute(dict(action="load", revision=revision)), self._loaded)

    def _loaded(self, result):
        self.meta = result
        if self.followers:
            self._label_pictures()
        fps = result["fps"]
        self.rate.setText(f"{fps:g}fps")
        self.seek.setEnabled(True)
        if self.carry:
            first, last, looping = self.carry
            self.carry = None
            self.range = [self.frame_at(first), self.frame_at(last)]
            self.show_message(f"IN F{self.range[0]}  OUT F{self.range[1]}")
            if looping:
                self.looping = True
                self.loop.setText("looping")
                self.loops.start()
        if self.compare_id is not None:
            match = next((n for n in result.get("notes") or [] if n["id"] == self.compare_id), None)
            self.compare_id = None
            if match and match.get("suggestion"):
                self.jump_at = self._times()[match["suggestion"]["frame"]]
                self.show_message("Possible match. Verify the shot.")
            else:
                self.show_message("Same time only. No clear match.")
        self._notes(result.get("notes") or [])
        self._load_changes()
        try:
            self.notes_stamp = (self.session.folder / ".feedback.sqlite3").stat().st_mtime_ns
        except OSError:
            self.notes_stamp = None
        if self.jump_at is not None and not self._playing():
            self.show_frame(self.frame_at(self.jump_at))
        self.jump_at = None  # Play pressed while the version opened: the paused jump no longer applies.
        self._position(self.media.position())

    # Changes -------------------------------------------------------------------------------

    def _load_changes(self):
        """Compare the shown version's saved plan with the previous version's, off the UI thread."""
        if self.current is None:
            return
        paths = [item["path"] for item in self.items]
        index = next((i for i, item in enumerate(self.items) if item["id"] == self.current["id"]), -1)
        self.change_rows = None
        folder, path = self.session.folder, self.current["path"]

        def work():
            said = reasons(folder).get(live_activity.revision_key(path), [])
            return index, changes_between(paths, index), said, answered(folder)

        self._run("changes", work, self._changes)

    def _changes(self, result):
        index, found, said, self.answered_in = result
        rows = self.change_rows = found["changes"]
        self.change_panel.show_changes(rows, index, index - 1 if index > 0 else None, found["method"])
        self.change_panel.show_reasons(said)
        self._show_answers()
        self.changes_button.setStyleSheet(f"color: {CHANGE};" if rows or said or self.change_panel.answers else "")
        self._draw_rail()

    def _show_answers(self):
        """List the notes this version answered, at their spot in this version when it can be found."""
        if self.current is None:
            return
        times = self._times()
        answers = []
        for note in self.note_rows:
            if self.answered_in.get(note["id"]) != self.current["id"]:
                continue
            frame = self.note_frame(note)
            seconds = times[frame] if frame is not None and 0 <= frame < len(times) else None
            answers.append(dict(seconds=seconds, text=note["text"], status=note["status"], reply=note["reply"]))
        self.change_panel.show_answers(answers)

    def toggle_changes(self):
        if self.change_panel.isHidden():
            if self.current is None:
                return
            self.change_panel.show()
        else:
            self.change_panel.hide()
            self.setFocus()
        self._draw_rail()

    # Replay -------------------------------------------------------------------------------

    def toggle_replay(self):
        """Open the agent's journaled steps at the first one on the shown version and go to it, or close them."""
        if not self.replay_panel.isHidden():
            self.replay_panel.hide()
            self.setFocus()
            return
        if self.session is None:
            return
        folder = self.session.folder
        self.replay_panel.show()
        self._run("replay", lambda: steps(folder), self._replay_loaded)

    def _replay_keys(self) -> dict[str, int]:
        return {live_activity.revision_key(item["path"]): index for index, item in enumerate(self.items)}

    def _replay_loaded(self, found: list):
        self.replay_steps = found
        here = self.current and live_activity.revision_key(self.current["path"])
        self.replay_index = next((i for i, step in enumerate(found) if step["version"] == here), 0)
        self._replay_show(jump=True)

    def replay_move(self, direction: int):
        if not self.replay_steps:
            return
        target = max(0, min(len(self.replay_steps) - 1, self.replay_index + direction))
        if target != self.replay_index:
            self.replay_index = target
            self._replay_show(jump=True)

    def _replay_seconds(self, step: dict) -> list[float]:
        """The step's named times, then its critique frames at this player's frame rate."""
        fps = (self.meta or {}).get("fps") or 0
        frames = [frame / fps for frame in step.get("frames", [])] if fps else []
        return step["seconds"] + [t for t in frames if t not in step["seconds"]]

    def _replay_show(self, jump: bool):
        if not self.replay_steps:
            self.replay_panel.show_step(None, 0, 0, None, [])
            return
        step = self.replay_steps[self.replay_index]
        version = self._replay_keys().get(step["version"])
        seconds = self._replay_seconds(step)
        self.replay_panel.show_step(step, self.replay_index + 1, len(self.replay_steps), version, seconds)
        if jump and version is not None:
            self._replay_go(version, seconds[0] if seconds else None)

    def _replay_go(self, version: int, seconds: Optional[float]):
        self.media.pause()
        self.track.setChecked(False)
        # Checking "latest" would open the newest version itself, before the step's time is known.
        self.latest.blockSignals(True)
        self.latest.setChecked(version == len(self.items) - 1)
        self.latest.blockSignals(False)
        self.select(version, seconds)

    def _replay_time(self, seconds: float):
        if self.replay_steps:
            version = self._replay_keys().get(self.replay_steps[self.replay_index]["version"])
            if version is not None:
                self._replay_go(version, seconds)

    def _change_picked(self, seconds: float):
        if self.meta:
            self.go_to_time(seconds)

    def _picked(self, index: int):
        if 0 <= index < len(self.items):
            self.latest.setChecked(index == len(self.items) - 1)
            self.select(index)

    def step_version(self, delta: int):
        if not self.items or self.current is None:
            return
        index = max(0, min(len(self.items) - 1, self.versions.currentIndex() + delta))
        self.latest.setChecked(index == len(self.items) - 1)
        self.select(index)

    def _read_session(self, folder: Path):
        try:
            job = json.loads((folder / ".session.json").read_text(encoding="utf8"))
            line = f"> {job.get('title', 'Live')} / {job.get('message', '')}".rstrip(" /")
        except (OSError, ValueError, AttributeError):
            line = "> waiting for agent activity"
        if self.task.text() != line:
            self.task.setText(line)

    def _read_marker(self):
        path = self.current and self.current.get("marker")
        cue = None
        if path:
            try:
                cue = json.loads(Path(path).read_text(encoding="utf8"))
            except (OSError, ValueError):
                cue = None
        self.cue = cue
        self._update_point()
        self._draw_rail()
        if not cue:
            return
        updated = float(cue.get("updated", 0))
        if updated > self.marker_seen:
            self.marker_seen = updated
            if self.track.isChecked():
                self.media.pause()
                if self.meta:
                    self.go_to_time(float(cue["seconds"]))
                else:
                    self.jump_at = float(cue["seconds"])  # Shown once this version has loaded.

    # Time and frames ----------------------------------------------------------------------

    def _times(self) -> list[float]:
        meta = self.meta or {}
        if meta.get("times"):
            return meta["times"]
        fps, count = meta.get("fps") or 1, meta.get("count") or 0
        return [i / fps for i in range(count)]

    def frame_at(self, seconds: float) -> int:
        times = self._times()
        if not times:
            return 0
        return max(0, min(len(times) - 1, bisect.bisect_right(times, seconds + 1e-6) - 1))

    def _duration(self, ms: int):
        self.seek.blockSignals(True)
        self.seek.setRange(0, max(0, ms))
        if self.settling is not None:
            self.seek.setValue(self.settling)  # A new range must not drag the handle to the start.
        self.seek.blockSignals(False)

    def _settle(self, ms: Optional[int]):
        """Hold the rail and frame counter at ``ms`` until the newly opened version reaches it."""
        self.settling = ms
        if ms is not None:
            QTimer.singleShot(3000, lambda: self.settling == ms and self._settle(None))

    def _position(self, ms: int):
        if self.settling is not None:
            if abs(ms - self.settling) > 80:
                return  # A freshly opened file reports 0 before it seeks; that is not a real position.
            self.settling = None
        if self.screen.still is None and self.stepping is None:
            self.frame = self.frame_at(ms / 1000)
        if not self.seek.isSliderDown():
            times = self._times()
            if not self._playing() and times and self.meta:
                # Paused, the rail sits on the shown frame's time, not the decoder's nearby position.
                ms = int(times[max(0, min(len(times) - 1, self.frame))] * 1000)
            self.seek.blockSignals(True)
            self.seek.setValue(ms)
            self.seek.blockSignals(False)
        self._show_clock()
        self._update_point()

    def frame_clock(self, index: int) -> str:
        """Format hh:mm:ss:ff, where ff counts frames inside the current second."""
        times = self._times()
        if not times:
            return "00:00:00:00"
        whole = int(times[index] + 1e-7)
        first = self.frame_at(whole + 1e-7)
        if times[first] < whole - 1e-7:
            first += 1
        return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}:{index - first:02d}"

    def _sync_compare(self):
        """Move every other picture to the main player's moment."""
        if not self.followers or not self.meta:
            return
        playing = self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        times = self._times()
        if playing:
            seconds = self.media.position() / 1000
        else:
            seconds = times[max(0, min(len(times) - 1, self.frame))]
        # A shorter focused version stops at its end; the others keep the moment the user was at.
        ended = not playing and self.frame >= len(times) - 1 and self.at > times[-1] + 1e-3
        if ended:
            seconds = self.at
        note = f"ended at {times[-1]:.2f}s" if ended else ""
        if self.screen.note != note:
            self.screen.note = note
            self.screen.update()
        for follower in self.followers:
            follower.follow(seconds, playing)

    def _show_clock(self):
        if self.meta is None and self.current is not None:
            return  # Keep the last reading while the next version opens instead of flashing F0/0.
        self.clock.setText(self.frame_clock(self.frame))
        self.counter.setText(f"F{self.frame}/{(self.meta or {}).get('count', 0)}")
        if self.followers:
            self.screen.counter = self.counter.text()
            self.screen.update()
            self._sync_compare()

    def _update_point(self):
        cue = self.cue
        point = None
        if cue and cue.get("point") and len(cue["point"]) == 2 and self.meta:
            shown = self._times()[self.frame] if self.screen.still is not None else self.media.position() / 1000
            if abs(shown - float(cue["seconds"])) < 0.25:
                point = tuple(cue["point"])
        if point != self.screen.point:
            self.screen.point = point
            self.screen.update()

    def _playing(self) -> bool:
        """Whether playback runs, or will resume once the version being opened has loaded."""
        if self.opening is not None:
            return self.opening[1]
        return self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _scrub(self, ms: int):
        if self.opening is not None:
            self.opening = (ms, self.opening[1])
        self._settle(None)
        self.stepping = None
        self.track.setChecked(False)
        self.screen.show_still(None)
        self.media.setPosition(ms)

    def go_to_time(self, seconds: float):
        self.show_frame(self.frame_at(seconds))

    def step(self, delta: int):
        if not self.meta:
            return
        self.media.pause()
        self.track.setChecked(False)
        times = self._times()
        if times:
            self.at = times[max(0, min(len(times) - 1, self.frame + delta))]  # The user picked a new moment.
        self.show_frame(self.frame + delta)

    def jump_cut(self, direction: int):
        cuts = (self.meta or {}).get("cuts") or []
        if direction < 0:
            target = next((c for c in reversed(cuts) if c < self.frame), 0)
        else:
            target = next((c for c in cuts if c > self.frame), None)
        if target is None or (direction < 0 and target == self.frame):
            self.show_message("No more known cuts.")
            return
        self.step(target - self.frame)

    def show_frame(self, index: int):
        """Decode the exact frame by timestamp; playback resumes from it."""
        times = self._times()
        if not times or self.current is None:
            return
        index = max(0, min(len(times) - 1, index))
        self.frame = self.stepping = index
        self._settle(int(times[index] * 1000))  # The rail goes straight to the stepped frame.
        if not self.seek.isSliderDown():
            self.seek.blockSignals(True)
            self.seek.setValue(int(times[index] * 1000))
            self.seek.blockSignals(False)
        self._show_clock()
        item = self.current

        def decode():
            clock, _ = self.session.load(item["id"], item["path"])
            return _bgr_image(clock.pixels(index))

        def shown(image):
            # Play, a scrub or a newer step clears ``stepping``; a late frame must not pull playback back.
            if self.current is item and self.stepping == index:
                self.stepping = None
                self.screen.show_still(image)
                self.media.setPosition(int(times[index] * 1000))
                self._update_point()

        self._run("frame", decode, shown)

    # Controls -----------------------------------------------------------------------------

    def toggle_play(self):
        if self.current is None:
            return
        if self.opening is not None:
            self.opening = (self.opening[0], not self.opening[1])
            return
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            return
        self.track.setChecked(False)
        if self.screen.still is not None or self.stepping is not None:
            self.media.setPosition(int(self._times()[self.frame] * 1000))
            self.screen.show_still(None)
        self.stepping = None
        self.media.play()

    def restart_play(self):
        if self.current is None:
            return
        self.stepping = None
        self._settle(None)
        self.screen.show_still(None)
        self.media.setPosition(0)
        self.media.play()

    def toggle_mute(self):
        self.audio.setMuted(not self.audio.isMuted())
        self.mute.setStyleSheet(f"color: {AMBER if self.audio.isMuted() else TEXT};")
        self.mute.setText("muted" if self.audio.isMuted() else "mute")

    # Notes, range, loop ---------------------------------------------------------------------

    def set_range(self, edge: int):
        if not self.meta:
            return
        self.step(0)
        self.range[edge] = self.frame
        start, end = self.range
        if start is not None and end is not None and end < start:
            self.range = [end, start]
        start, end = self.range
        self.show_message(f"IN F{'-' if start is None else start}  OUT F{'-' if end is None else end}")
        self._draw_rail()

    def clear_range(self, keep_carry: bool = False):
        self.loops.stop()
        self.range = [None, None]
        self.looping = False
        self.loop.setText("loop")
        if not keep_carry:
            self.carry = None
        self._draw_rail()

    def toggle_loop(self):
        if not self.meta:
            return
        if self.looping:
            self.looping = False
            self.loop.setText("loop")
            self.loops.stop()
            return
        if None in self.range:
            self.show_message("Set a range with [ and ] first.")
            return
        self.looping = True
        self.loop.setText("looping")
        self.loops.start()
        self._restart_loop()

    def _restart_loop(self):
        self.stepping = None
        self._settle(None)
        self.screen.show_still(None)
        self.media.setPosition(int(self._times()[self.range[0]] * 1000))
        self.media.play()

    def _loop_tick(self):
        playing = self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if self.looping and self.meta and None not in self.range and playing:
            if self.frame_at(self.media.position() / 1000) > self.range[1]:
                self._restart_loop()

    def toggle_notes(self):
        if not self.note_panel.isHidden() and not self.note_panel.writing:
            self.close_notes()
        else:
            self.show_notes()

    def show_notes(self):
        if not self.meta or self.note_panel.writing:
            return
        self.track.setChecked(False)
        self.latest.setChecked(False)
        self.note_panel.current_revision = self.current["id"]
        self.note_panel.open_list()

    def write_note(self):
        if not self.meta or self.note_panel.writing:
            return
        self.track.setChecked(False)
        self.latest.setChecked(False)
        self.step(0)
        first = last = self.frame
        if None not in self.range:
            first, last = self.range
        self.note_target = (self.current, first, last)
        self.versions.setEnabled(False)
        self.note_panel.open_editor(f"V{self.versions.currentIndex()}  F{first}-{last}")

    def close_notes(self):
        self.note_panel.close_panel()
        self.versions.setEnabled(True)
        self.setFocus()

    def save_comment(self, text: str):
        if not self.note_target:
            return
        if not text.strip():
            self.note_panel.body.setText("Enter a comment before saving.")
            return
        item, first, last = self.note_target
        if item is not self.current:
            self.note_panel.body.setText("Version changed. Recheck the spot.")
            return
        request = dict(action="add", revision=item["id"], frame=first, end=last, text=text.strip())

        def saved(result):
            self.close_notes()
            self._notes(result["notes"])
            self.show_message("Saved. The agent reads it at its next review.")

        self.background.call("add", lambda: self.session.execute(request), saved, self.note_panel.body.setText)

    def decide(self, note: dict):
        status = "pending" if note["status"] == "resolved" else "resolved"
        request = dict(action="decision", revision=self.current["id"], id=note["id"], version=note["version"],
                       status=status)
        self.background.call("decision", lambda: self.session.execute(request),
                             lambda result: self._notes(result["notes"], note["id"]), self.show_message)

    def _version_index(self, revision: str) -> Optional[int]:
        return next((i for i, item in enumerate(self.items) if item["id"] == revision), None)

    def open_original(self, note: dict):
        index = self._version_index(note["revision"])
        if index is not None:
            self.media.pause()
            self.latest.setChecked(False)
            self.select(index, note["seconds"])

    def compare_note(self, note: dict):
        self.media.pause()
        last = len(self.items) - 1
        if note["revision"] == self.current["id"] and self.versions.currentIndex() == last:
            self.show_message("Already on the latest version.")
        elif note["revision"] == self.current["id"]:
            self.compare_id = note["id"]
            self.select(last, note["seconds"])
        elif note.get("suggestion"):
            self.step(note["suggestion"]["frame"] - self.frame)
        else:
            self.show_message("No clear match. Open the original.")

    def move_note(self, direction: int):
        options = [(abs(at - self.frame), at, note["id"]) for note in self.note_rows
                   if (at := self.note_frame(note)) is not None and (at - self.frame) * direction > 0]
        if not options:
            self.show_message("No more notes this way. N lists all.")
            return
        _, at, key = min(options)
        self.step(at - self.frame)
        self.show_notes()
        self.note_panel.select_id(key)

    def cycle_version(self, direction: int):
        """Go to the next (1) or previous (-1) version at the same moment, wrapping around the list."""
        if len(self.items) < 2 or not self.meta:
            return
        index = self.versions.currentIndex()
        target = (index + direction) % len(self.items)
        if None not in self.range:
            times = self._times()
            self.carry = (times[self.range[0]], times[self.range[1]], self.looping)
        self.latest.setChecked(target == len(self.items) - 1)
        self.select(target)

    def open_dialog(self):
        if self.note_panel.writing:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open a video", "",
                                              "Video (*.mp4 *.m4v *.mov *.mkv *.webm *.avi)")
        if path:
            self.open_video(path)

    def open_video(self, path: str, confirm: bool = True):
        if self.note_panel.writing:
            return
        if self.items and confirm:
            answer = QMessageBox.question(
                self, "ClipFlow",
                "Open this video as a new V0? Current versions and their notes leave the list but stay on disk.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.media.pause()
        self.latest.setChecked(True)
        self.track.setChecked(False)
        self.status.setText("Preparing video...")
        request = dict(action="open", path=path, folder=self.session.folder)

        def opened(result):
            self.show_message(f"Opened {result['opened']}")
            self.refresh()

        self.background.call("open", lambda: self.session.execute(request), opened, self.show_message)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = [url for url in event.mimeData().urls() if url.isLocalFile()]
        if urls:
            self.open_video(urls[0].toLocalFile())

    def event(self, event):
        # Tab normally moves keyboard focus; here it walks through the versions.
        if (event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
                and not self.note_panel.writing and all(p.isHidden() for p in self.panels.values())):
            if not event.isAutoRepeat():
                self.cycle_version(-1 if event.key() == Qt.Key.Key_Backtab else 1)
            return True
        return super().event(event)

    # Compare ----------------------------------------------------------------------------------

    def _wire_screen(self, screen: "Screen"):
        screen.viewed.connect(lambda: self._link_view(screen))
        screen.clicked.connect(lambda: self.focus_picture(self.order.index(screen)) if screen in self.order else None)
        screen.tag_clicked.connect(lambda: self._version_menu(screen))

    def _link_view(self, source: "Screen"):
        """Zoom and pan are shared, so the same detail is compared in every version."""
        for screen in self.order:
            if screen is not source:
                screen.match_view(source)
        if self.screen.other is not None:
            self.screen.update()

    def _version_index_of(self, item: Optional[dict]) -> Optional[int]:
        return next((i for i, row in enumerate(self.items) if item and row["id"] == item["id"]), None)

    def toggle_compare(self):
        """Open the previous version beside this one, or go back to a single picture."""
        if self.followers:
            self._close_compare()
            return
        index = self._version_index_of(self.current)
        if index is None or len(self.items) < 2:
            self.show_message("Compare needs two versions.")
            return
        other = index - 1 if index > 0 else index + 1
        self._add_follower(self.items[other], before=other < index)
        self.show_message("Compare: click a picture or press 1-4 to hear it; W wipes; C closes.")

    def add_picture(self):
        """Add the next version not on screen yet, up to four pictures."""
        if not self.followers:
            self.toggle_compare()
            return
        if len(self.order) >= MAX_PICTURES:
            self.show_message(f"Up to {MAX_PICTURES} pictures.")
            return
        shown = {self.current["id"]} | {f.item["id"] for f in self.followers if f.item}
        spare = [row for row in reversed(self.items) if row["id"] not in shown]
        if not spare:
            self.show_message("Every version is on screen.")
            return
        if self.wiping:
            self.toggle_wipe()
        self._add_follower(spare[0])

    def _add_follower(self, item: dict, before: bool = False):
        screen = Screen()
        screen.hint = "loading..."
        self._wire_screen(screen)
        follower = Follower(screen, self.session, self._run, _bgr_image, f"compare-{id(screen)}", self.video_pool)
        self.followers.append(follower)
        if before:
            self.order.insert(self.order.index(self.screen), screen)
        else:
            self.order.append(screen)
        follower.show(item)
        screen.match_view(self.screen)
        self._lay_out()
        self._sync_compare()

    def close_picture(self, screen: "Screen"):
        follower = next((f for f in self.followers if f.screen is screen), None)
        if follower is None:
            return
        follower.stop()
        self.followers.remove(follower)
        self.order.remove(screen)
        screen.setParent(None)
        screen.deleteLater()
        if not self.followers:
            self._close_compare()
        else:
            self._lay_out()

    def _close_compare(self):
        if self.wiping:
            self.toggle_wipe()
        for follower in self.followers:
            follower.stop()
            follower.screen.setParent(None)
            follower.screen.deleteLater()
        self.followers.clear()
        self.order = [self.screen]
        self._lay_out()
        self.show_message("Single picture.")

    def _lay_out(self):
        """Side by side for two, a 2x2 grid for three or four, or one picture when wiping."""
        while self.grid.count():
            self.grid.takeAt(0)
        compare = len(self.order) > 1
        shown = [self.screen] if self.wiping else self.order
        columns = 1 if len(shown) == 1 else 2
        for position, screen in enumerate(shown):
            self.grid.addWidget(screen, position // columns, position % columns)
            screen.show()
        for screen in self.order:
            if screen not in shown:
                screen.hide()
        for column in range(2):
            self.grid.setColumnStretch(column, 1 if column < columns else 0)
        for row in range(2):
            self.grid.setRowStretch(row, 1 if row < (len(shown) + columns - 1) // columns else 0)
        self._label_pictures()
        self.compare.setStyleSheet(f"color: {GREEN}; border-bottom: 2px solid {GREEN};" if compare else "")

    def _label_pictures(self):
        compare = len(self.order) > 1
        for number, screen in enumerate(self.order, 1):
            follower = next((f for f in self.followers if f.screen is screen), None)
            item = self.current if screen is self.screen else follower and follower.item
            index = self._version_index_of(item)
            screen.tag = f"{number}  V{index:02d}" if compare and index is not None else ""
            screen.framed = (GREEN if screen is self.screen else "#3A4144") if compare and not self.wiping else None
            if screen is self.screen:
                screen.note = ""
                screen.counter = self.counter.text() if compare else ""
            screen.update()
        if self.wiping and self.followers:
            partner = self.followers[0]
            index = self._version_index_of(partner.item)
            self.screen.other_tag = f"V{index:02d}  {partner.screen.counter}" if index is not None else ""
            self.screen.update()

    def toggle_wipe(self):
        """Overlay the first other version on the focused one, split by a draggable line."""
        if not self.wiping and len(self.order) != 2:
            self.show_message("Wipe compares two pictures: press C first." if len(self.order) < 2
                              else "Wipe compares two pictures: close the others first.")
            return
        self.wiping = not self.wiping
        partner = self.followers[0].screen
        if self.wiping:
            self.screen.other = partner
            self.screen.split = 0.5
            partner.changed.connect(self._wipe_changed)
        else:
            self.screen.other = None
            self.screen.unsetCursor()
            try:
                partner.changed.disconnect(self._wipe_changed)
            except (RuntimeError, TypeError):
                pass
        self._lay_out()
        self.show_message("Wipe: drag the line. W goes back to side by side." if self.wiping else "Side by side.")

    def _wipe_changed(self):
        self._label_pictures()

    def focus_picture(self, position: int):
        """Make picture ``position`` (0-based) the main player: its sound, Tab, notes and keys."""
        if position >= len(self.order) or self.order[position] is self.screen:
            return
        screen = self.order[position]
        follower = next(f for f in self.followers if f.screen is screen)
        target, previous = follower.item, self.current
        index = self._version_index_of(target)
        if index is None or previous is None:
            return
        # Swap places so each version stays where it was on screen; only the focus frame moves.
        main_at = self.order.index(self.screen)
        self.order[main_at], self.order[position] = screen, self.screen
        follower.show(previous)
        self.latest.setChecked(index == len(self.items) - 1)
        self.select(index)
        self._lay_out()

    def _upscale(self):
        """Open the enhancement dialog at the displayed revision and frame."""
        from clipflow.interfaces.commands.live_qt_enhancement import UpscaleDialog

        times = self._times()
        if not self.current or not times:
            self.show_message("Open a video to compare models.")
            return
        seconds = self.media.position() / 1000 if self._playing() else times[min(self.frame, len(times)-1)]
        self.media.pause()
        dialog = UpscaleDialog(self, self.current["path"], seconds)
        dialog.exec()
        dialog.deleteLater()

    def _version_menu(self, screen: "Screen"):
        """The tag on each picture opens a list of versions, plus add and close."""
        menu = QMenu(self)
        menu.setStyleSheet(f"QMenu {{ background: #15191B; border: 1px solid #23292B; color: {TEXT}; }}"
                           f" QMenu::item:selected {{ background: #24302A; }}")
        follower = next((f for f in self.followers if f.screen is screen), None)
        current = self.current if screen is self.screen else follower and follower.item
        for index, row in enumerate(self.items):
            action = menu.addAction(f"V{index:02d}  -  {row['name']}")
            action.setCheckable(True)
            action.setChecked(bool(current) and row["id"] == current["id"])
            action.triggered.connect(lambda _=False, i=index, s=screen: self._show_version_in(s, i))
        menu.addSeparator()
        if len(self.order) < MAX_PICTURES:
            menu.addAction("Add a picture  (Shift+C)").triggered.connect(self.add_picture)
        if follower is not None:
            menu.addAction("Close this picture").triggered.connect(lambda: self.close_picture(screen))
        menu.addAction("Back to one picture  (C)").triggered.connect(self._close_compare)
        menu.exec(screen.mapToGlobal(screen.tag_rect.bottomLeft().toPoint()))
        self.setFocus()

    def _show_version_in(self, screen: "Screen", index: int):
        if screen is self.screen:
            self.latest.setChecked(index == len(self.items) - 1)
            self.select(index)
            return
        follower = next(f for f in self.followers if f.screen is screen)
        follower.show(self.items[index])
        self._label_pictures()
        self._sync_compare()

    def toggle_panel(self, name: str):
        panel = self.panels[name]
        if not panel.isHidden():
            panel.hide()
            self.setFocus()
            self._mark_open()
            return
        for other in self.panels.values():
            other.hide()
        self.media.pause()
        panel.open()
        self._mark_open()

    def _mark_open(self):
        """Light the icon of the open panel; player keys pause while a panel has the keyboard."""
        free = all(panel.isHidden() for panel in self.panels.values())
        for shortcut, always in getattr(self, "shortcuts", []):
            shortcut.setEnabled(always or free)
        for name, button in self.buttons.items():
            shown = name in self.panels and not self.panels[name].isHidden()
            button.setStyleSheet(f"background: #1E2326; border-bottom: 2px solid {GREEN};" if shown else "")

    def _switched(self, result):
        """Another project is now watched: start over with its versions."""
        self.items, self.current, self.meta, self.at = [], None, None, 0.0
        for path in self.watcher.directories():
            self.watcher.removePath(path)
        self.versions.clear()
        self._clear()
        self.refresh()
        self.show_message(f"Opened {result.get('name', 'project')}.")
        self.setFocus()

    def toggle_on_top(self):
        on = not bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        self.show()
        self.show_message("Always on top. Ctrl+T releases." if on else "No longer on top.")

    def toggle_help(self):
        self.toggle_panel("help")

    def show_message(self, text: str):
        self.status.setText(text)
        QTimer.singleShot(5000, lambda: self.status.text() == text and self.status.setText(""))

    def _state(self, state):
        self.play.setText("pause" if state == QMediaPlayer.PlaybackState.PlayingState else "play")
        if state != QMediaPlayer.PlaybackState.StoppedState:
            self._sync_compare()

    def _status(self, status):
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self.loading = True
        # setSource reports LoadedMedia for the old file first; only the load that follows LoadingMedia counts.
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self.opening is not None and self.loading:
            ms, playing = self.opening
            self.opening, self.loading = None, False
            if self.stepping is None:
                self.media.setPosition(ms)
            if playing:
                self.media.play()
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.at = 0.0

    def _failed(self, error, text):
        self.screen.hint = "Cannot play this file. " + (text or "Try an H.264 MP4 or another version.")
        self.screen.frame = None
        self.screen.update()

    def keyPressEvent(self, event):
        mods, repeat = event.modifiers(), event.isAutoRepeat()
        latin = latin_key(event)
        if self.handle_key(event.key(), mods, repeat) or (
                latin is not None and latin != event.key() and self.handle_key(latin, mods, repeat)):
            event.accept()
        else:
            super().keyPressEvent(event)

    def handle_key(self, key: int, mods, repeat: bool = False) -> bool:
        """Act on one key press; ``False`` leaves it to the focused widget.

        :param repeat: The key is held down; toggles ignore repeats.
        """
        shift = mods & Qt.KeyboardModifier.ShiftModifier
        ctrl = mods & Qt.KeyboardModifier.ControlModifier
        alt = mods & Qt.KeyboardModifier.AltModifier
        shortcuts = {Qt.Key.Key_P: "projects", Qt.Key.Key_Comma: "settings", Qt.Key.Key_L: "library"}
        if ctrl and key in shortcuts:
            self.toggle_panel(shortcuts[key])
        elif ctrl and key == Qt.Key.Key_T:
            self.toggle_on_top()
        elif key == Qt.Key.Key_F1 or (key in (Qt.Key.Key_H, Qt.Key.Key_Question) and not self.note_panel.writing
                                      and (not self.help.isHidden() or all(
                                          p.isHidden() for p in self.panels.values()))):
            if not repeat:
                self.toggle_help()
        elif any(not panel.isHidden() for panel in self.panels.values()):
            return False  # Panels own the keyboard while open.
        elif key == Qt.Key.Key_Escape:
            if not self.note_panel.isHidden():
                self.close_notes()
            elif not self.change_panel.isHidden():
                self.toggle_changes()
            elif not self.replay_panel.isHidden():
                self.toggle_replay()
            else:
                self.clear_range()
        elif self.note_panel.writing:
            return False  # The comment box owns the keyboard.
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            pass  # Never click a focused button by accident.
        elif (key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self.replay_panel.isHidden()
              and not (ctrl or alt or shift)):
            if not repeat:
                self.replay_move(-1 if key == Qt.Key.Key_Left else 1)
        elif ctrl and key == Qt.Key.Key_O:
            self.open_dialog()
        elif key == Qt.Key.Key_G:
            if not repeat:
                self.track.toggle()
        elif key == Qt.Key.Key_C and not ctrl:
            if not repeat:
                self.add_picture() if shift else self.toggle_compare()
        elif key == Qt.Key.Key_W and not ctrl:
            if not repeat:
                self.toggle_wipe()
        elif key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4):
            if self.followers:
                self.focus_picture(key - Qt.Key.Key_1)
        elif key == Qt.Key.Key_Space:
            self.toggle_play()
        elif key == Qt.Key.Key_Home:
            self.restart_play()
        elif not self.meta:
            return False
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            direction = -1 if key == Qt.Key.Key_Left else 1
            if alt:
                self.jump_cut(direction)
            elif ctrl:
                self.step(self.frame_at(self._times()[self.frame] + direction) - self.frame)
            else:
                # Shift moves a share of the clip, so long and short clips both cross in twenty presses.
                share = max(1, round(len(self._times()) * SHIFT_SHARE)) if shift else 1
                self.step(direction * share)
        elif key == Qt.Key.Key_End:
            self.step(len(self._times()) - 1 - self.frame)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.move_note(-1 if key == Qt.Key.Key_Up else 1)
        elif key == Qt.Key.Key_M:
            self.write_note()
        elif key == Qt.Key.Key_N:
            self.toggle_notes()
        elif key == Qt.Key.Key_D:
            if not repeat:
                self.toggle_changes()
        elif key == Qt.Key.Key_R and not ctrl:
            if not repeat:
                self.toggle_replay()
        elif key == Qt.Key.Key_L:
            self.toggle_loop()
        elif key == Qt.Key.Key_BracketLeft:
            self.set_range(0)
        elif key == Qt.Key.Key_BracketRight:
            self.set_range(1)
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.screen.set_zoom(self.screen.zoom * 1.25)
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.screen.set_zoom(max(1.0, self.screen.zoom / 1.25))
        elif key == Qt.Key.Key_0:
            self.screen.reset_zoom()
        elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            self.step_version(-1 if key == Qt.Key.Key_PageUp else 1)
        else:
            return False
        return True

    def closeEvent(self, event):
        for follower in self.followers:
            follower.stop()
        self.timer.stop()
        self.loops.stop()
        self.panels["settings"].watch.stop()  # Downloads keep going; a closed window no longer reads them.
        self.media.stop()
        self.pool.clear()
        self.video_pool.clear()
        self.pool.waitForDone(2000)
        self.background.close()
        self.panels["library"].motion.close()
        super().closeEvent(event)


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


def run(folder: Path, base: Optional[Path] = None) -> int:
    """Open the Qt player on ``folder`` and block until the window closes."""
    import tempfile

    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    quiet_ffmpeg()
    if sys.platform == "win32":
        import ctypes

        # Without its own app id Windows groups the window under python.exe and shows Python's icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ClipFlow.Player")
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("ClipFlow")
    app.setWindowIcon(app_icon())
    with tempfile.TemporaryDirectory(prefix="clipflow-live-") as tmp:
        window = LiveWindow(folder, Path(tmp), base=base)
        window.show()
        print(f"ClipFlow  |  Watching {folder}", flush=True)
        return app.exec()
