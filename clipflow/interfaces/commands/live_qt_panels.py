"""Projects, settings and library panels for the Qt player, drawn over the video area."""

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QByteArray, QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QSplitter,
    QStyledItemDelegate,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from clipflow.interfaces.commands.live_qt_art import svg as art_svg

GREEN, AMBER, BLUE, RED, DIM, TEXT, SOFT = "#68E09F", "#FFC172", "#9FCBFA", "#FF9678", "#70787B", "#D9DEDF", "#A6B0B4"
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
}


def _render(document: bytes, size: QSize) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(document))
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return pixmap


def icon(name: str) -> QIcon:
    """A line icon that brightens on hover."""
    result = QIcon()
    for mode, color in ((QIcon.Mode.Normal, "#A6B0B4"), (QIcon.Mode.Active, "#FFFFFF")):
        body = ICONS[name].format(c=color)
        document = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'.encode()
        result.addPixmap(_render(document, QSize(48, 48)), mode)
    return result


def illustration(key: str, width: int = 240) -> QPixmap:
    return _render(art_svg(key), QSize(width, width // 2))


def label(text: str = "", color: str = TEXT, size: Optional[int] = None, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setStyleSheet(f"color: {color};" + (f" font-size: {size}px;" if size else ""))
    widget.setWordWrap(wrap)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse if wrap else
                                   Qt.TextInteractionFlag.NoTextInteraction)
    return widget


def tag(text: str, color: str = SOFT, background: str = "#23292C") -> QLabel:
    widget = QLabel(text)
    widget.setStyleSheet(f"background: {background}; color: {color}; padding: 1px 6px; font-size: 11px;")
    return widget


def button(text: str, color: str = TEXT) -> QPushButton:
    widget = QPushButton(text)
    widget.setStyleSheet(f"color: {color};")
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


def thumb(path: Optional[str], width: int, height: int) -> QLabel:
    widget = QLabel()
    widget.setFixedSize(width, height)
    widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
    widget.setStyleSheet("background: #050606; color: #464D50; font-size: 11px;")
    image = QImage(path) if path else QImage()
    if image.isNull():
        widget.setText("no preview")
    else:
        scaled = image.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                              Qt.TransformationMode.SmoothTransformation)
        x, y = (scaled.width() - width) // 2, (scaled.height() - height) // 2
        widget.setPixmap(QPixmap.fromImage(scaled.copy(x, y, width, height)))
    return widget


def stamp(seconds) -> str:
    if not seconds:
        return ""
    return time.strftime("%d.%m %H:%M", time.localtime(float(seconds)))


def count(number: int, word: str) -> str:
    return f"1 {word}" if number == 1 else f"{number} {word}s"


def reveal(path: str) -> None:
    """Show a file in the system file manager."""
    target = Path(path)
    if sys.platform == "win32":
        subprocess.Popen(["explorer.exe", f"/select,{target}"])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target.parent if target.is_file() else target)])


class _Signal(QObject):
    finished = Signal(int, object)


class _Task(QRunnable):
    def __init__(self, seq, work, signal):
        super().__init__()
        self.seq, self.work, self.signal = seq, work, signal

    def run(self):
        try:
            result = self.work()
        except Exception as exc:  # Shown in the panel; one failure must not close it.
            result = exc
        self.signal.finished.emit(self.seq, result)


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


class Background:
    """Run panel requests one at a time; only the newest answer per channel is applied."""

    def __init__(self):
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)
        self.signal = _Signal()
        self.signal.finished.connect(self._done)
        self.seq = 0
        self.latest: dict[str, int] = {}
        self.handlers: dict[int, tuple[str, Callable, Callable]] = {}

    def call(self, channel: str, work: Callable[[], object], then: Callable[[object], None],
             failed: Callable[[str], None]) -> None:
        self.seq += 1
        self.latest[channel] = self.seq
        self.handlers[self.seq] = (channel, then, failed)
        self.pool.start(_Task(self.seq, work, self.signal))

    def _done(self, seq, result):
        channel, then, failed = self.handlers.pop(seq)
        if self.latest.get(channel) != seq:
            return
        if isinstance(result, Exception):
            failed(str(result)[:240] or type(result).__name__)
        else:
            then(result)

    def close(self):
        self.pool.clear()
        self.pool.waitForDone(3000)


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

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.closed.emit()
            event.accept()
            return
        super().keyPressEvent(event)


def _card_style(frame: QFrame, selected: bool) -> None:
    edge = f"border: 1px solid {GREEN}; border-left: 3px solid {frame.accent};" if selected else (
        f"border: 1px solid {CARD}; border-left: 3px solid {frame.accent};")
    frame.setStyleSheet(f"QFrame#card {{ background: {CARD}; {edge} }}" + frame.extra)


def selectable(widget: QListWidget) -> QListWidget:
    """Outline the card of the current row."""
    def changed(current, previous):
        for item, on in ((previous, False), (current, True)):
            frame = widget.itemWidget(item) if item else None
            if frame is not None and hasattr(frame, "accent"):
                _card_style(frame, on)
    widget.currentItemChanged.connect(changed)
    return widget


def _card(accent: str, fade: bool = False) -> tuple[QFrame, QHBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    frame.accent, frame.extra = accent, (" QLabel { color: #70787B; }" if fade else "")
    _card_style(frame, False)
    row = QHBoxLayout(frame)
    row.setContentsMargins(8, 6, 10, 6)
    row.setSpacing(10)
    return frame, row


class ProjectsPanel(Panel):
    """List workspaces and their sessions; open one in this window."""

    def __init__(self, parent, session, background: Background, switched: Callable[[dict], None]):
        super().__init__("Projects", parent)
        self.session, self.background, self.switched = session, background, switched
        self.rows: list[dict] = []
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("filter")
        self.filter.textChanged.connect(self.fill)
        self.all = QCheckBox("show test folders")
        self.all.toggled.connect(self.fill)
        self.header.addSpacing(12)
        self.header.addWidget(self.filter, 1)
        self.header.addWidget(self.all)
        body = QHBoxLayout()
        self.projects = selectable(QListWidget())
        self.projects.currentRowChanged.connect(lambda _: self.fill_sessions())
        self.projects.itemDoubleClicked.connect(lambda _: self.activate())
        side = QVBoxLayout()
        side.addWidget(label("Sessions", SOFT))
        self.hint = label("", DIM, 11, wrap=True)
        side.addWidget(self.hint)
        self.sessions = selectable(QListWidget())
        self.sessions.itemDoubleClicked.connect(lambda _: self.activate())
        side.addWidget(self.sessions, 1)
        body.addWidget(self.projects, 3)
        body.addSpacing(12)
        body.addLayout(side, 2)
        self.layout_.addLayout(body, 1)
        self.footer = label("Enter or double click opens    Esc back", DIM)
        self.status = label("", SOFT, wrap=True)
        self.layout_.addWidget(self.footer)
        self.layout_.addWidget(self.status)

    def open(self):
        super().open()
        self.status.setText("Reading projects...")
        self.background.call("projects", lambda: self.session.execute(dict(action="projects")), self.loaded,
                             self.status.setText)
        self.filter.setFocus()

    def loaded(self, result):
        self.rows = result["projects"]
        missing = [r for r in result["requirements"] if not r["ok"]]
        self.status.setText("; ".join(f"{r['name']} missing. {r['fix']}" for r in missing) or
                            "Player ready: " + ", ".join(r["name"] for r in result["requirements"]) + " found.")
        self.fill()

    def fill(self):
        selected = self.current()
        self.projects.clear()
        text = self.filter.text().strip().casefold()
        recent = time.time() - 3600
        for row in self.rows:
            if row["hidden"] and not self.all.isChecked() and not row["current"]:
                continue
            if text and text not in row["name"].casefold():
                continue
            notes = int(row.get("open_notes") or 0)
            accent = GREEN if row["current"] else AMBER if notes else "#23292C"
            frame, line = _card(accent, row["hidden"])
            line.addWidget(thumb(row.get("thumb"), 112, 63))
            text_column = QVBoxLayout()
            text_column.setSpacing(4)
            text_column.addWidget(label(row["name"], TEXT, 14))
            tags = QHBoxLayout()
            tags.setSpacing(6)
            if row["current"]:
                tags.addWidget(tag("open now", "#0C0D0F", GREEN))
            kind = {"live": "live history", "previews": "previews only"}.get(row["kind"], "unreadable")
            tags.addWidget(tag(kind))
            noun = "preview" if row["kind"] == "previews" else "version"
            tags.addWidget(tag(count(int(row.get("versions") or 0), noun), TEXT))
            if notes:
                tags.addWidget(tag(count(notes, "open note"), "#0C0D0F", AMBER))
            if row.get("agent") and float(row["agent"]) > recent:
                minutes = int((time.time() - float(row["agent"])) / 60)
                tags.addWidget(tag("agent now" if minutes < 1 else f"agent {minutes}m ago", AMBER))
            tags.addStretch(1)
            text_column.addLayout(tags)
            line.addLayout(text_column, 1)
            when = label(stamp(row.get("modified")), DIM, 11)
            when.setAlignment(Qt.AlignmentFlag.AlignTop)
            line.addWidget(when)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, row)
            item.setSizeHint(QSize(0, 78))
            self.projects.addItem(item)
            self.projects.setItemWidget(item, frame)
            if (selected and row["live"] == selected["live"]) or (not selected and row["current"]):
                self.projects.setCurrentItem(item)
        if self.projects.currentRow() < 0 and self.projects.count():
            self.projects.setCurrentRow(0)
        if not self.projects.count():
            self.hint.setText("No project matches the filter.")
        self.fill_sessions()

    def current(self) -> Optional[dict]:
        item = self.projects.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def fill_sessions(self):
        self.sessions.clear()
        row = self.current()
        if not row:
            return
        if row["kind"] == "previews":
            self.hint.setText("Opening this project turns its finished previews into versions you can review.")
            return
        rows = row.get("session_rows") or []
        self.hint.setText("Each agent run or opened video starts a session. Pick one to bring it back."
                          if len(rows) > 1 else
                          "One session so far. A new agent run or opened video adds another here.")
        for entry in rows:
            frame, line = _card(GREEN if entry["active"] else "#23292C")
            column = QVBoxLayout()
            column.setSpacing(2)
            title = label(entry["title"], TEXT)
            title.setTextFormat(Qt.TextFormat.PlainText)
            column.addWidget(title)
            meta = f"{stamp(entry['started'])}   {count(int(entry['versions']), 'version')}"
            column.addWidget(label(meta + ("   current" if entry["active"] else ""), DIM, 11))
            line.addLayout(column, 1)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setSizeHint(QSize(0, 48))
            self.sessions.addItem(item)
            self.sessions.setItemWidget(item, frame)
            if entry["active"]:
                self.sessions.setCurrentItem(item)

    def activate(self):
        row = self.current()
        if not row:
            return
        request = dict(action="switch", path=row["live"])
        chosen = self.sessions.currentItem()
        entry = chosen.data(Qt.ItemDataRole.UserRole) if chosen else None
        if entry and not entry["active"]:
            request["session"] = entry["id"]
        self.status.setText(f"Opening {row['name']}...")

        def done(result):
            self.hide()
            self.switched(result)

        self.background.call("switch", lambda: self.session.execute(request), done, self.status.setText)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.activate()
            event.accept()
            return
        super().keyPressEvent(event)


def _same(first: str, second: str) -> bool:
    """Compare two paths as the system does: C:/a and c:\\a are the same folder on Windows."""
    return os.path.normcase(os.path.normpath(first or ".")) == os.path.normcase(os.path.normpath(second or "."))


class LibraryRow(QStyledItemDelegate):
    """Paint only visible rows and elide long filenames without widening the pane."""

    def paint(self, painter, option, index):
        entry = index.data(Qt.ItemDataRole.UserRole)
        rect = option.rect
        selected = option.state & QStyle.StateFlag.State_Selected
        hover = option.state & QStyle.StateFlag.State_MouseOver
        painter.save()
        painter.setClipRect(rect)
        painter.fillRect(rect, QColor("#193128" if selected else "#1B2023" if hover else "#111416"))
        if selected:
            painter.fillRect(rect.left(), rect.top(), 3, rect.height(), QColor(GREEN))
        area = rect.adjusted(12, 0, -10, 0)
        if entry.get("thumb"):
            pixmap = QPixmap(entry["thumb"])
            if not pixmap.isNull():
                painter.drawPixmap(area.left(), area.center().y() - 14, 50, 28, pixmap)
                area.adjust(60, 0, 0, 0)
        metrics = option.fontMetrics
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        meta = "file moved" if entry.get("missing") else entry["meta"].split("  up to")[0]
        if entry.get("subtype") and not entry.get("missing"):
            meta = entry["subtype"]
        elif entry.get("controls") and not entry.get("missing"):
            meta = count(len(entry["controls"]), "control")
        meta = metrics.elidedText(meta, Qt.TextElideMode.ElideRight, area.width() // 3)
        painter.setPen(QColor(RED if entry.get("missing") else GREEN if selected else "#899599"))
        painter.drawText(area, right, meta)
        area.adjust(0, 0, -metrics.horizontalAdvance(meta) - 12, 0)
        painter.setPen(QColor("#F1FFF7" if selected else TEXT))
        painter.drawText(area, left, metrics.elidedText(entry["title"], Qt.TextElideMode.ElideRight, area.width()))
        painter.restore()


class LibraryPanel(Panel):
    """Browse and play effects, transitions, overlays, sounds, music, analyzed sources and saved scenes."""

    def __init__(self, parent, session, background: Background):
        from clipflow.interfaces.commands.live_qt_media import MediaPreview

        super().__init__("Library", parent)
        self.session, self.background = session, background
        self.motion = Background()  # Its own thread: a slow effect never holds up browsing.
        self.category = "visual"
        self.visual_stamp = None
        self.polling = False
        self.watch = QTimer(self)
        self.watch.setInterval(1500)
        self.watch.timeout.connect(self.check_publications)
        self.counts: list[dict] = []
        self.item: Optional[dict] = None
        self.offset = 0
        self.tabs = QHBoxLayout()
        self.header.addSpacing(15)
        self.header.addLayout(self.tabs)
        self.tabs.setSpacing(2)
        self.header.addStretch(1)
        self.header.addWidget(label("Ctrl+F  search    Space  play", SOFT, 11))
        self.refresh = button("Refresh", GREEN)
        self.refresh.clicked.connect(lambda: self.request(True))
        self.header.addWidget(self.refresh)
        body = QHBoxLayout()
        body.setSpacing(16)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(3)
        splitter.setStyleSheet("QSplitter::handle { background: #252B2D; }")
        body.addWidget(splitter, 1)
        catalog = QWidget()
        catalog.setMinimumWidth(240)
        middle = QVBoxLayout(catalog)
        middle.setContentsMargins(0, 0, 10, 0)
        tools = QHBoxLayout()
        self.filter = QLineEdit()
        self.filter.setClearButtonEnabled(True)
        self.filter.setMinimumWidth(70)
        tools.addWidget(self.filter, 1)
        middle.addLayout(tools)
        facets = QHBoxLayout()
        for name in ("group", "origin", "placement", "subtype"):
            box = QComboBox()
            box.setAccessibleName(name)
            box.setStyleSheet("QComboBox { color: #D9DEDF; background: #181B1E; border: 1px solid #464D50; "
                              "padding: 4px 5px; } QComboBox:hover { border-color: #68E09F; }"
                              "QComboBox QAbstractItemView { background: #181B1E; color: #D9DEDF; "
                              "selection-background-color: #224334; }")
            box.setMinimumWidth(112)
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            box.currentIndexChanged.connect(self.filter_changed)
            setattr(self, name, box)
            facets.addWidget(box, 1)
        self.reset_filters()
        middle.addLayout(facets)
        self.typing = QTimer(self)
        self.typing.setSingleShot(True)
        self.typing.setInterval(180)
        self.typing.timeout.connect(self.search)
        self.filter.textChanged.connect(lambda _: self.typing.start())
        self.filter.returnPressed.connect(lambda: self.list.setFocus())
        self.list = QListWidget()
        self.list.setMouseTracking(True)
        self.list.setItemDelegate(LibraryRow(self.list))
        self.list.setUniformItemSizes(True)
        self.list.setStyleSheet("QListWidget::item { margin: 0 0 1px 0; }")
        self.list.currentItemChanged.connect(lambda *_: self.select())
        self.list.itemDoubleClicked.connect(lambda _: self.preview.toggle_play())
        middle.addWidget(self.list, 1)
        page = QHBoxLayout()
        self.footer = label("", SOFT, 11, wrap=True)
        self.footer.setTextFormat(Qt.TextFormat.PlainText)
        page.addWidget(self.footer, 1)
        self.previous = button("Prev", GREEN)
        self.next = button("Next", GREEN)
        for control, step in ((self.previous, -1), (self.next, 1)):
            control.clicked.connect(lambda _, delta=step: self.turn_page(delta))
            control.hide()
            page.addWidget(control)
        middle.addLayout(page)
        splitter.addWidget(catalog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        detail_widget = QWidget()
        detail = QVBoxLayout(detail_widget)
        detail.setContentsMargins(10, 0, 0, 0)
        self.preview = MediaPreview()
        self.preview_title = label("PREVIEW", SOFT, 11)
        detail.addWidget(self.preview_title)
        self.name = label("", TEXT, 15, wrap=True)
        self.meta = label("", SOFT, wrap=True)
        self.detail = label("", TEXT, wrap=True)
        self.path = label("", DIM, 11, wrap=True)
        for field in (self.name, self.detail, self.path):
            field.setTextFormat(Qt.TextFormat.PlainText)
        actions = QHBoxLayout()
        self.reveal = button("Show in folder")
        self.reveal.clicked.connect(lambda: self.item and self.item.get("path") and reveal(self.item["path"]))
        self.copy = button("Copy reference", GREEN)
        self.copy.clicked.connect(self.copy_reference)
        actions.addWidget(self.copy)
        actions.addWidget(self.reveal)
        actions.addStretch(1)
        for widget in (self.preview, self.name, self.meta, self.detail, self.path):
            detail.addWidget(widget)
        detail.addLayout(actions)
        detail.addStretch(1)
        scroll.setWidget(detail_widget)
        scroll.setMinimumWidth(250)
        splitter.addWidget(scroll)
        splitter.setSizes([410, 560])
        self.layout_.addLayout(body, 1)
        self.clear()

    def copy_reference(self):
        if self.item:
            ref = self.item.get("reference") or self.item["key"]
            QApplication.clipboard().setText(ref)
            self.copy.setText("Copied")

    @staticmethod
    def choices(box, title, values):
        box.blockSignals(True)
        box.clear()
        box.addItem(title, "")
        for value in values:
            box.addItem(value[0].upper() + value[1:], value)
        box.setVisible(bool(values))
        box.blockSignals(False)

    def reset_filters(self):
        visual = self.category == "visual"
        origins = {"media": (), "visual": ("built-in", "personal", "project"), "audio": ("personal", "project")}
        self.choices(self.group, "All types", ())
        self.choices(self.origin, "All origins", origins[self.category])
        self.choices(self.placement, "All uses", ("shot", "transition", "overlay") if visual else ())
        self.choices(self.subtype, "All formats", ())

    def filter_changed(self):
        if self.sender() is self.group and self.category == "visual":
            group = self.group.currentData()
            if group == "Scenes":
                self.choices(self.subtype, "All engines", ("Blender", "HyperFrames"))
            elif group == "Assets":
                self.choices(self.subtype, "All formats", ("Image", "Video", "Subtitle"))
            else:
                self.choices(self.subtype, "All formats", ())
            if group in ("Scenes", "Assets"):
                self.choices(self.placement, "All uses", ())
            elif self.placement.count() <= 1:
                self.choices(self.placement, "All uses", ("shot", "transition", "overlay"))
        self.search()

    def search(self):
        self.offset = 0
        self.request(False)

    def turn_page(self, step):
        self.offset = max(0, self.offset + step * self.page_size)
        self.request(False)

    def open(self):
        super().open()
        self.request(True)
        self.watch.start()
        self.filter.setFocus()

    def check_publications(self):
        if self.isHidden() or self.category != "visual" or self.polling:
            return
        self.polling = True
        request = dict(action="library_stamp", category=self.category)
        self.background.call("library_stamp", lambda: self.session.execute(request),
                             self._checked, lambda _: self._checked(None))

    def _checked(self, stamp):
        self.polling = False
        if (stamp is not None and stamp != self.visual_stamp and not self.isHidden()
                and self.category == "visual"):
            self.request(False)

    def hide(self):
        if hasattr(self, "watch"):
            self.watch.stop()
        if hasattr(self, "preview"):
            self.preview.stop()
        super().hide()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_F and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.filter.setFocus()
            self.filter.selectAll()
            event.accept()
            return
        # Space plays from the list; in the filter it still types a space.
        if event.key() == Qt.Key.Key_Space and not self.filter.hasFocus():
            self.preview.toggle_play()
            event.accept()
            return
        super().keyPressEvent(event)

    def request(self, refresh: bool):
        self.footer.setText("Reading...")
        # A fast search can supersede the first request before its tab counts arrive.
        request = dict(action="library", category=self.category, query=self.filter.text().strip(),
                       group=self.group.currentData() or "", origin=self.origin.currentData() or "",
                       placement=self.placement.currentData() or "", subtype=self.subtype.currentData() or "",
                       offset=self.offset,
                       refresh=refresh or not self.counts)
        self.background.call("library", lambda: self.session.execute(request), self.loaded, self.footer.setText)

    def fill_tabs(self):
        while self.tabs.count():
            self.tabs.takeAt(0).widget().deleteLater()
        for tab in self.counts:
            key = tab["id"]
            active = key == self.category
            number = "?" if tab["count"] is None else f"{tab['count']:,}"
            widget = button(f"{tab['label']}  {number}")
            widget.setStyleSheet("QPushButton { padding: 6px 10px; border: none; " +
                                 ("background: #193128; color: #68E09F; border-bottom: 2px solid #68E09F;"
                                  if active else "color: #A6B0B4;") +
                                 "} QPushButton:hover { background: #20292A; }")
            widget.clicked.connect(lambda _=False, name=key: self.choose(name))
            self.tabs.addWidget(widget)
            if active:
                self.filter.setPlaceholderText("Search " + tab["label"].lower())
                self.preview_title.setText("PREVIEW   /   " + tab["label"].upper())

    def choose(self, category: str):
        if category == self.category:
            return
        self.category = category
        self.typing.stop()
        self.offset = 0
        self.reset_filters()
        self.list.clear()
        self.clear()
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.blockSignals(False)
        self.fill_tabs()
        self.request(False)

    def loaded(self, result):
        if result.get("category") != self.category:
            return
        if result.get("counts"):
            self.counts = result["counts"]
        self.visual_stamp = result.get("stamp")
        for tab in self.counts:
            if tab["id"] in result.get("visual_counts", {}):
                tab["count"] = result["visual_counts"][tab["id"]]
        self.fill_tabs()
        self.group.blockSignals(True)
        selected = self.group.currentData()
        self.group.clear()
        self.group.addItem("All types", "")
        for group in result.get("groups", []):
            self.group.addItem(group, group)
        if selected and self.group.findData(selected) < 0:
            self.group.addItem(selected, selected)
        self.group.setCurrentIndex(max(0, self.group.findData(selected)))
        self.group.setVisible(self.group.count() > 1)
        self.group.blockSignals(False)
        current_key = self.item["key"] if self.item else None
        self.list.clear()
        for entry in result["items"]:
            item = QListWidgetItem(entry["title"])
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setToolTip(entry["title"] + "  /  " + entry["meta"])
            item.setSizeHint(QSize(0, max(35, self.list.fontMetrics().height() + 12)))
            self.list.addItem(item)
        shown = self.list.count()
        total = result["total"]
        self.offset = result.get("offset", 0)
        self.page_size = result.get("limit", 300)
        for control in (self.previous, self.next):
            control.setVisible(total > self.page_size)
        self.previous.setEnabled(self.offset > 0)
        self.next.setEnabled(self.offset + shown < total)
        self.footer.setText(result.get("empty") or (
            f"{self.offset + 1:,} - {self.offset + shown:,} of {total:,}" if total > shown
            else count(total, "item")))
        if result.get("unavailable"):
            self.footer.setText("Unavailable: " + ", ".join(result["unavailable"]))
        if shown:
            index = next((i for i, row in enumerate(result["items"]) if row["key"] == current_key), 0)
            self.list.setCurrentRow(index)
        else:
            self.clear()

    def clear(self):
        self.item = None
        self.preview.show_image(None)
        for widget in (self.name, self.meta, self.detail, self.path):
            widget.setText("")
        self.reveal.hide()
        self.copy.hide()

    def select(self):
        chosen = self.list.currentItem()
        entry = chosen.data(Qt.ItemDataRole.UserRole) if chosen else None
        if not entry:
            return
        self.item = entry
        self.name.setText(entry["title"])
        fields = [entry.get("subtype") or entry["group"], entry["meta"]]
        fields.extend(use.title() for use in entry["placements"])
        self.meta.setText("  /  ".join(dict.fromkeys(fields)))
        self.detail.setText("")
        self.path.setText(entry.get("path") or "")
        self.preview.show_image(None, "Preparing preview...")
        self.reveal.setVisible(bool(entry.get("path")))
        self.copy.setText("Copy reference")
        self.copy.show()
        request = dict(action="library_item", category=entry["source"], key=entry["key"])
        self.background.call("library_item", lambda: self.session.execute(request), self.shown,
                             lambda message: self.item == entry and self.preview.show_image(None, message))

    def shown(self, result):
        if self.isHidden() or not self.item or result.get("key") != self.item["key"]:
            return
        image = QImage(result["image"]) if result.get("image") else QImage()
        lines = [result["description"]] if result.get("description") else []
        if result.get("controls"):
            lines.append("Controls: " + ", ".join(result["controls"]))
        if result.get("parameters"):
            lines.append("Controls: " + ", ".join(f"{k} = {v}" for k, v in result["parameters"].items()))
        if result.get("tags"):
            lines.append("Tags: " + ", ".join(result["tags"]))
        if result.get("kind") == "python" and result.get("play"):
            self.item.update(result)
            self.path.setText(result["path"])
            self.reveal.show()
            self.preview.play_media("video", result["media"], image)
            lines.append("Saved demo. Press Space or double-click to play.")
        elif result.get("play"):
            self.preview.play_media(result["play"], result["media"], image)
            lines.append({"audio": "Click the waveform to jump; Space or double-click plays.",
                          "video": "Plays here with its sound; Space or double-click plays."}[result["play"]])
        elif image.isNull():
            self.preview.show_image(None, {"recipe": "Layered sound recipe", "subtitle": "Subtitle style (.ass)"}.get(
                result.get("kind"), "File not found" if result.get("missing") else "No preview"))
        else:
            self.preview.show_image(image)
        if result.get("motion"):
            lines.insert(0, "Rendering it on the preview clip...")
            category, key = self.item["source"], result["key"]
            shot = self.placement.currentData() == "shot"
            self.motion.call(
                "library_motion",
                lambda: self.session.execute(dict(action="library_motion", category=category, key=key, shot=shot)),
                self.start_motion, lambda message: self.item and self.item["key"] == key and self._motion_failed(message))
        if result.get("layers"):
            lines.append("Layers: " + ", ".join(result["layers"]))
        if result.get("problem"):
            lines.append(result["problem"])
        if result.get("missing"):
            lines.append("The file is no longer at this path. Analysis results are kept.")
        self.detail.setText("\n".join(lines))

    def start_motion(self, result: dict):
        """Loop the item on the preview clip; the plain clip is one click away."""
        if not self.item or result.get("key") != self.item["key"] or self.isHidden():
            return
        overlay = self.item["source"] == "overlays"
        self.preview.start_clip(result, ("overlay on", "overlay off") if overlay else ("effect on", "effect off"))
        where = (f"Plays on {result['sample']}." if result.get("custom") else
                 "Plays on the built-in sample. Use your own clip in Settings: Effect preview video.")
        if overlay and self.item.get("kind") == "video":
            where += " Videos without transparency use screen blending: black disappears."
        if overlay and self.item.get("kind") == "subtitle":
            where += " The first subtitle is moved to the start."
        self.detail.setText("\n".join([where, *self._lines()]))

    def _lines(self) -> list[str]:
        return [line for line in self.detail.text().split("\n") if line and not line.startswith("Rendering it")]

    def _motion_failed(self, message: str):
        self.detail.setText("\n".join([f"No moving preview: {message}", *self._lines()]))


class HelpPanel(Panel):
    """Keys grouped by task, as cards in two columns."""

    def __init__(self, parent: QWidget, groups: tuple, note: str):
        super().__init__("help", parent)
        self.header.addStretch(1)
        self.header.addWidget(label("F1 or Esc closes", DIM, 11))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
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
                row.addWidget(chip)
                row.addWidget(label(text, SOFT, 12), 1)
                lines.addLayout(row)
            side = heights.index(min(heights))  # Balance the columns by row count.
            sides[side].addWidget(card)
            heights[side] += len(rows) + 2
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
