"""The Library panel (Ctrl+L): this edit's shots and songs, effects and sounds, to attach to a note for the agent."""

from bisect import bisect_left
from pathlib import Path
from threading import Event
from typing import Callable, Optional

from PySide6.QtCore import QEvent, QRect, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from clipflow.live.library.footage import clock
from clipflow.live.library.library_data import AUDIO_EFFECT_GROUP, LIMIT, PICTURED, visual_sources
from clipflow.live.window.background import Background
from clipflow.live.window.keyboard import latin_key
from clipflow.live.window.panels.media_preview import MediaPreview
from clipflow.live.window.style import ACCENT, GREEN, SOFT, TEXT
from clipflow.live.window.widgets import Panel, button, label, reveal

TABS = (("media", "Media"), ("visual", "Visual"), ("audio", "Audio"))
TILE = QSize(166, 118)
ENTRY = Qt.ItemDataRole.UserRole


def _picture(path: Optional[str], size: QSize) -> Optional[QPixmap]:
    """Load a small picture once; painting asks for it on every mouse move."""
    if not path:
        return None
    key = f"{path}@{size.width()}"
    pixmap: Optional[QPixmap] = QPixmapCache.find(key)  # type: ignore[call-overload]  # Missing from the Qt hints.
    if pixmap is None or pixmap.isNull():
        pixmap = QPixmap(path).scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        QPixmapCache.insert(key, pixmap)
    return pixmap


class LibraryRow(QStyledItemDelegate):
    """Paint a line of the list, or a picture tile for a shot."""

    def paint(self, painter: QPainter, option, index):
        entry, rect = index.data(ENTRY), option.rect
        selected = option.state & QStyle.StateFlag.State_Selected
        hover = option.state & QStyle.StateFlag.State_MouseOver
        painter.save()
        painter.setClipRect(rect)
        palette = option.palette
        painter.fillRect(rect, palette.highlight() if selected else palette.base() if hover else palette.alternateBase())
        area = rect.adjusted(10, 0, -10, 0)
        if entry["kind"] == "shot":
            frame = QRect(rect.left() + 4, rect.top() + 4, rect.width() - 8, rect.height() - 28)
            painter.fillRect(frame, palette.window())
            if pixmap := _picture(entry.get("thumb"), frame.size()):
                painter.drawPixmap(frame.center() - pixmap.rect().center(), pixmap)
            area = QRect(rect.left() + 6, rect.bottom() - 22, rect.width() - 12, 20)
            if entry["used"]:
                painter.fillRect(area.right() - 7, area.center().y() - 3, 7, 7, QColor(GREEN))
                area.adjust(0, 0, -13, 0)
        elif entry.get("source") in PICTURED and entry.get("thumb", True):  # Room for a picture still being read.
            if pixmap := _picture(entry.get("thumb"), QSize(50, 28)):
                painter.drawPixmap(area.left(), area.center().y() - pixmap.height() // 2, pixmap)
            area.adjust(60, 0, 0, 0)
        painter.setPen(palette.link().color() if selected else QColor(TEXT))
        painter.drawText(area, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         option.fontMetrics.elidedText(entry["title"], Qt.TextElideMode.ElideRight, area.width()))
        painter.restore()


# Items whose own file plays, so a part of it means something to the agent.
MARKABLE = ("shot", "music", "sound", "recipe")


def request_text(entry: dict, marked: Optional[tuple[float, float]] = None) -> str:
    """Word a note that asks the agent for one Library item, naming it the way its tools do.

    Args:
        marked: Start and end in seconds of the only part to use.
    """
    if entry["kind"] == "shot":
        start, end = marked or (entry["start"], entry["end"])
        part = f" {start:.2f}-{end:.2f}s" if end else ""
        return f"Use this shot here: {entry['reference']}{part}"
    if entry["kind"] == "audio_effect":
        return f"Apply this audio effect here: {entry['title']} ({entry['path']})"
    kind = {"sound": "sound", "music": "song", "recipe": "sound recipe", "scene": "scene", "image": "overlay",
            "video": "overlay"}.get(entry["kind"], "effect")
    return f"Use this {kind} here: {entry['title']} ({entry.get('reference') or entry['key']})" + (
        f", only {marked[0]:.2f}-{marked[1]:.2f}s of it" if marked else "")


class LibraryPanel(Panel):
    """Find a shot, an effect or a sound, play it and ask the agent to use it."""

    attach = Signal(str, str)  # An item's title and the words that ask the agent for it.

    def __init__(self, parent, session, background: Background):
        super().__init__("Library", parent)
        self.session, self.background = session, background
        self.motion = Background()  # Its own thread: a slow effect never holds up browsing.
        self.deep = Background()  # Search by meaning loads a model first.
        self.pictures = Background()
        self.catalog = Background(skip_stale=True)
        self.preparing: Optional[dict] = None
        self.media_page: Optional[tuple[dict, dict]] = None
        self.warmed = False
        self.items = Background()  # A slow preview of one item never holds up the next tab.
        self.waves = Background()
        self.recipes = Background()
        self.cancelled = Event()
        self.reading = False  # One frame is read at a time, so scrolling never queues hidden shots.
        self.revision: Callable[[], Optional[str]] = lambda: None  # The version on screen.
        self.moment: Callable[[], str] = lambda: ""  # The frames a new note would be on.
        self.category = "media"
        self.visual_stamp = None
        self.polling = False
        self.item: Optional[dict] = None
        self.wanted: Optional[str] = None  # An id or reference to select once it is listed.
        self.offset, self.page_size = 0, LIMIT
        self.drawn: Optional[tuple] = None  # What the list shows now, so the same answer is not drawn again.
        self.thumbs: dict[tuple, Optional[str]] = {}  # Pictures read so far, kept while the list is drawn again.
        self.fresh: set[tuple] = set()  # The rows whose pictures were checked since the panel opened.
        self.card: Optional[dict] = None  # The prepared preview of the chosen item.
        self.watch = QTimer(self)
        self.watch.setInterval(1500)
        self.watch.timeout.connect(self.check_publications)

        self.header.addSpacing(15)
        self.tabs = {}
        for key, name in TABS:
            tab = self.tabs[key] = button(name)
            tab.clicked.connect(lambda _=False, chosen=key: self.choose(chosen))
            self.header.addWidget(tab)
        self.header.addStretch(1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(3)
        self.layout_.addWidget(splitter, 1)
        splitter.addWidget(self._build_catalog())
        splitter.addWidget(self._build_detail())
        splitter.setSizes([460, 510])
        for field in (self.filter, self.list):
            field.installEventFilter(self)
        self._start_tab(self.category)

    def _build_catalog(self) -> QWidget:
        """Make the left side: search, the list and its pages."""
        catalog = QWidget()
        catalog.setMinimumWidth(240)
        left = QVBoxLayout(catalog)
        left.setContentsMargins(0, 0, 10, 0)
        tools = QHBoxLayout()
        self.filter = QLineEdit()
        self.filter.setClearButtonEnabled(True)
        self.filter.setToolTip("Ctrl+F")
        self.group = QComboBox()
        self.group.setAccessibleName("Show only")
        self.group.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.group.currentIndexChanged.connect(self.search)
        tools.addWidget(self.filter, 1)
        tools.addWidget(self.group)
        left.addLayout(tools)
        self.typing = QTimer(self)
        self.typing.setSingleShot(True)
        self.typing.setInterval(180)
        self.typing.timeout.connect(self.search)
        self.filter.textChanged.connect(lambda _: self.typing.start())
        self.filter.returnPressed.connect(lambda: self.list.setFocus())
        left.addWidget(self._build_list(), 1)
        page = QHBoxLayout()
        self.footer = label("", SOFT, 11, wrap=True)
        self.footer.setTextFormat(Qt.TextFormat.PlainText)
        page.addWidget(self.footer, 1)
        self.previous, self.next = button("Prev", ACCENT), button("Next", ACCENT)
        for control, step in ((self.previous, -1), (self.next, 1)):
            control.clicked.connect(lambda _, delta=step: self.turn_page(delta))
            control.hide()
            page.addWidget(control)
        left.addLayout(page)
        return catalog

    def _build_list(self) -> QListWidget:
        self.list = QListWidget()
        self.list.setMouseTracking(True)
        self.list.setItemDelegate(LibraryRow(self.list))
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.list.verticalScrollBar().setSingleStep(30)  # The wheel moves three steps at a time.
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setStyleSheet("QListWidget::item { margin: 0 0 1px 0; }")
        self.list.currentItemChanged.connect(lambda *_: self.select())
        self.list.itemDoubleClicked.connect(lambda _: self.preview.toggle_play())
        self.list.verticalScrollBar().valueChanged.connect(lambda _: self.next_picture())
        return self.list

    def _build_detail(self) -> QWidget:
        """Make the right side: a preview of the selected item and what to do with it."""
        side = QWidget()
        side.setMinimumWidth(250)
        right = QVBoxLayout(side)
        right.setContentsMargins(10, 0, 0, 0)
        self.preview = MediaPreview()
        self.name = label("", TEXT, 15, wrap=True)
        self.detail = label("", SOFT, wrap=True)
        for field in (self.name, self.detail):
            field.setTextFormat(Qt.TextFormat.PlainText)
        actions = QHBoxLayout()
        self.take = button("Attach to note", ACCENT)
        self.take.setToolTip("Add it to a note on the frame you stopped at")
        self.take.clicked.connect(self.attach_part)
        self.reveal = button("Show in folder")
        self.reveal.clicked.connect(self.show_in_folder)
        actions.addWidget(self.take)
        actions.addWidget(self.reveal)
        actions.addStretch(1)
        for widget in (self.preview, self.name, self.detail):
            right.addWidget(widget)
        right.addLayout(actions)
        right.addStretch(1)
        return side

    def prepare(self):
        """Prepare the list without waiting for thumbnails of possibly hidden shots."""
        if self.drawn or self.preparing or self.category != "media" or self.filter.text():
            return
        self.preparing = request = self._listing(refresh=True)

        def ready(result):
            self.preparing = None
            if not self.drawn and request == self._listing(refresh=True):
                self._fill(result)
                self.next_picture()

        def failed(error):
            self.preparing = None
            if not self.isHidden() and request == self._listing(refresh=True):
                self.footer.setText(error)

        self.catalog.call("ahead", lambda: self.session.execute(request), ready, failed)

    def open(self):
        """Show what the panel showed last time and read everything again behind it."""
        super().open()
        self.wanted = self.item and self.item["key"]
        self.fresh.clear()
        moment = self.moment()
        self.take.setText(f"Attach to note at {moment}" if moment else "Attach to note")
        if self.item and self.card and self.card["key"] == self.item["key"]:
            self.shown(self.card, again=True)  # Closing the panel unloaded its sound or video.
        if self.drawn:
            self.list.doItemsLayout()
            self._settle()
        if self.preparing != self._listing(refresh=True):
            self.request(refresh=True)
        self.next_picture()
        self.watch.start()
        self.filter.setFocus()

    def show_item(self, category: str, title: str, key: str):
        """Find and select one item, for example a result of the agent's search."""
        self._start_tab("audio" if category == "audio_effects" else category, title)
        self.wanted = key
        self.request(refresh=False)

    def choose(self, category: str):
        if category != self.category:
            self._start_tab(category)
            self.request(refresh=False)

    def _start_tab(self, category: str, query: str = ""):
        self.category, self.offset, self.wanted = category, 0, None
        with QSignalBlocker(self.filter), QSignalBlocker(self.group):
            self.filter.setText(query)
            self.group.clear()
            self.group.hide()
        self.typing.stop()
        self.list.clear()
        self.drawn = None
        self.clear()
        tiles = category == "media"
        self.list.setViewMode(QListView.ViewMode.IconMode if tiles else QListView.ViewMode.ListMode)
        self.list.setMovement(QListView.Movement.Static)  # Changing the view mode resets it.
        self.list.setSpacing(3 if tiles else 0)
        self._light_tab()

    def _light_tab(self):
        for key, tab in self.tabs.items():
            tab.setStyleSheet(f"color: {ACCENT}; border-bottom: 2px solid {ACCENT};" if key == self.category else "")
        self.filter.setPlaceholderText({"media": "A line, a time or a file name", "visual": "What should it look like?",
                                        "audio": "Find a sound or audio effect"}[self.category])

    def search(self):
        self.offset = 0
        self.request(refresh=False)

    def turn_page(self, step: int):
        self.offset = max(0, self.offset + step * self.page_size)
        self.request(refresh=False)

    def check_publications(self):
        if self.isHidden() or self.category not in ("visual", "audio") or self.polling:
            return
        self.polling = True
        request = dict(action="library_stamp", category=self.category)
        self.background.call("library_stamp", lambda: self.session.execute(request),
                             self._checked, lambda _: self._checked(None))

    def _checked(self, stamp):
        self.polling = False
        if (stamp is not None and stamp != self.visual_stamp and not self.isHidden()
                and self.category in ("visual", "audio")):
            self.request(refresh=False)

    def _listing(self, refresh: bool) -> dict:
        return dict(action="library", category=self.category, query=self.filter.text().strip(),
                    group=self.group.currentData() or "", offset=self.offset, refresh=refresh, revision=self.revision())

    def request(self, refresh: bool):
        """List matches by name at once, then again with the closest by meaning in front."""
        request = self._listing(refresh)
        query = request["query"]
        deep = (len(query) > 2 and self.category != "media" and not self.wanted
                and request["group"] != AUDIO_EFFECT_GROUP)
        self.deep.cancel("meaning")  # An older search by meaning no longer applies.
        media = self.category == "media" and not query and not self.offset
        if media and not refresh and self.media_page and self.media_page[0] == request:
            self.loaded(self.media_page[1])

        def named(result):
            if media and not self.isHidden() and request == self._listing(refresh):
                self.media_page = dict(request, refresh=False), result
            self.loaded(result)
            if deep:
                self.footer.setText("Looking for close matches...")
                self.deep.call("meaning", lambda: self.session.execute(dict(request, meaning=True, refresh=False)),
                               self.loaded, self.footer.setText)

        self.catalog.call("library", lambda: self.session.execute(request), named, self.footer.setText)

    def loaded(self, result: dict):
        if result.get("category") != self.category or self.isHidden():
            return
        self._fill(result)
        self.next_picture()

    def _fill(self, result: dict):
        """Show an answer; a list that would look the same is left alone, so nothing flickers."""
        self.visual_stamp = result.get("stamp")
        look = (self.category, result["groups"], result["items"])
        if look != self.drawn:
            self._draw(result)
            self.drawn = look
        if not self.warmed and self.category == "media" and not self.isHidden():
            self.warmed = True
            self.deep.call("definitions", visual_sources, lambda _: None, lambda _: None)
        self.wanted = None
        shown, total = self.list.count(), result["total"]
        self.offset, self.page_size = result["offset"], result["limit"]
        self.previous.setVisible(self.offset > 0)
        self.next.setVisible(self.offset + shown < total)
        pages = f"{self.offset + 1:,} - {self.offset + shown:,} of {total:,}" if total > shown else ""
        self.footer.setText("Unavailable: " + ", ".join(result["unavailable"]) if result.get("unavailable")
                            else result.get("note") or result.get("empty") or pages)

    def _draw(self, result: dict):
        chosen = self.group.currentData()
        self.group.blockSignals(True)
        self.group.clear()
        if self.category != "media":
            self.group.addItem("All", "")
            for group in result["groups"]:
                self.group.addItem(group, group)
        self.group.setCurrentIndex(max(0, self.group.findData(chosen)))
        self.group.setVisible(self.group.count() > 2)
        self.group.blockSignals(False)
        # The first row is only a default, so a better first match may replace it.
        current = self.wanted or (self.item["key"] if self.item and self.list.currentRow() > 0 else None)
        self.list.blockSignals(True)
        self.list.clear()
        for entry in result["items"]:
            entry = dict(entry)
            if (key := (entry["kind"], entry["key"])) in self.thumbs:
                entry["thumb"] = self.thumbs[key]
            item = QListWidgetItem(entry["title"])
            item.setData(ENTRY, entry)
            item.setToolTip(entry["meta"] + ("\nIn this version" if entry.get("used") else "")
                            if entry["kind"] in ("shot", "music") else entry["title"])
            item.setSizeHint(TILE if entry["kind"] == "shot" else QSize(TILE.width() if self.category == "media" else 0, 34))
            self.list.addItem(item)
        self.list.blockSignals(False)
        if self.list.count():
            index = next((i for i, row in enumerate(result["items"])
                          if current and current in (row["key"], row.get("reference"))), 0)
            self.list.setCurrentRow(index)
        else:
            self.clear()

    @staticmethod
    def _picture_request(entry: dict) -> dict:
        if entry["kind"] == "shot":
            return dict(action="shot_image", path=entry["path"], start=entry["start"], end=entry["end"])
        return dict(action="library_card", item=entry)

    def next_picture(self):
        """Read the picture of one visible row; its answer asks for the next one."""
        if self.reading or self.category == "audio" or self.isHidden():
            return
        area = self.list.viewport().rect()
        # Rows run from top to bottom. Include the partly visible row above the viewport.
        count = self.list.count()
        start = bisect_left(range(count), area.top() - TILE.height(),
                            key=lambda row: self.list.visualItemRect(self.list.item(row)).top())
        for row in range(start, count):
            item = self.list.item(row)
            rect = self.list.visualItemRect(item)
            if rect.top() > area.bottom() + TILE.height():
                break
            if not rect.intersects(area):
                continue
            entry = item.data(ENTRY)
            name = entry["kind"], entry["key"]
            if name in self.fresh or (entry["kind"] != "shot" and entry.get("source") not in PICTURED):
                continue
            request = self._picture_request(entry)

            def done(image, row=row, name=name):
                self.reading = False
                self.thumbs[name] = image
                self.fresh.add(name)
                if self.item and self.item["kind"] == "shot" and name == ("shot", self.item["key"]):
                    if self.card:
                        self.card["image"] = image
                    if image:
                        self.preview.video_poster(QImage(image))
                item = self.list.item(row)
                now = item.data(ENTRY) if item is not None else None
                if now and (now["kind"], now["key"]) == name and ("thumb" not in now or now["thumb"] != image):
                    item.setData(ENTRY, dict(now, thumb=image))
                self.next_picture()

            self.reading = True
            self.pictures.call("shot", lambda asked=request: self.session.execute(asked), done,
                               lambda _, answer=done: answer(None))
            return

    # The chosen item

    def clear(self):
        self.cancelled.set()
        self.item = self.card = None
        self.preview.show_image(None)
        self.name.setText("")
        self.detail.setText("")
        self.reveal.hide()
        self.take.hide()

    def select(self):
        chosen = self.list.currentItem()
        entry = chosen.data(ENTRY) if chosen else None
        if not entry or self.item and entry["key"] == self.item["key"]:
            return
        self.cancelled.set()
        self.cancelled = cancelled = Event()
        self.item, self.card = entry, None
        self.name.setText(entry["title"])
        self.detail.setText("")
        self.preview.begin_loading()
        self.reveal.setVisible(bool(entry.get("path")))
        self.take.show()
        request = dict(action="library_item", category=entry["source"], key=entry["key"], item=entry, use_tile=True)

        def failed(message: str):
            if not cancelled.is_set() and self.item == entry:
                if self.preview.mode == "audio":
                    self.preview.loading.stop()
                    self.preview.picture.setText(message)
                else:
                    self.preview.show_image(None, message)

        worker = self.items
        if entry["kind"] == "recipe":
            worker = self.recipes
        elif entry["kind"] in ("sound", "music"):
            worker = self.waves
            if entry.get("path") and not self.isHidden():
                self.preview.play_media("audio", entry["path"], markable=True)
        worker.call("library_item", lambda: None if cancelled.is_set() else self.session.execute(request),
                    lambda result: None if cancelled.is_set() else self.shown(result), failed)

    def shown(self, result: dict, again: bool = False):
        """Show a prepared preview.

        Args:
            again: The preview shows this item already, so a moving one keeps its last picture until it plays.
        """
        if not self.item or result.get("key") != self.item["key"]:
            return
        self.card = result
        if self.isHidden():
            return  # Opening the panel shows it.
        if result["kind"] == "shot":
            result["image"] = self.thumbs.get(("shot", result["key"])) or result.get("image")
        image = QImage(result["image"]) if result.get("image") else QImage()
        lines = [result.get("description") or ""]
        if result["kind"] == "audio_effect":
            lines.insert(0, result["meta"])
        if result["kind"] == "shot":
            part = f"{clock(result['start'])} - {clock(result['end'])}" if result["end"] else ""
            words = result["meta"] if result["meta"] != Path(result["path"]).name else ""
            lines = [f"\u201c{words}\u201d" if words else "", "  ".join(filter(None, (Path(result["path"]).name, part)))]
        if result.get("layers"):
            lines.append("Made of: " + ", ".join(result["layers"]))
        lines.append(result.get("problem") or ("The file is no longer there." if result.get("missing") else ""))
        if result.get("play"):
            if result["kind"] == "python":
                self.item.update(path=result["path"])
                self.reveal.show()
            if not again and self.preview.mode == "audio" and result["media"] == self.item.get("path"):
                self.preview.set_waveform(image)
            else:
                self.preview.play_media(result["play"], result["media"], image, span=result.get("span"),
                                        markable=result["kind"] in MARKABLE)
        elif result.get("motion"):
            if not again or not image.isNull():
                self.preview.pending_motion(image)
        elif result["kind"] == "audio_effect":
            self.preview.show_image(None, "Python source")
        elif image.isNull():
            self.preview.show_image(None, "No preview")
        else:
            self.preview.show_image(image)
        if result.get("motion"):
            category, key = self.item["source"], result["key"]
            cancelled = self.cancelled
            request = dict(action="library_motion", category=category, key=key, shot=category == "effects",
                           compact=True, cancelled=cancelled.is_set)

            def failed(message: str):
                if not cancelled.is_set() and self.item and self.item["key"] == key:
                    self.preview.show_image(image, "No preview")
                    self.detail.setText(f"No moving preview: {message}")
                    self.detail.show()

            self.motion.call("library_motion", lambda: None if cancelled.is_set() else self.session.execute(request),
                             lambda result: None if cancelled.is_set() else self.start_motion(result), failed)
        self.detail.setText("\n".join(filter(None, lines)))
        self.detail.setVisible(bool(self.detail.text()))

    def show_in_folder(self):
        """Open the system's file window at the chosen item."""
        if self.item and self.item.get("path"):
            reveal(self.item["path"])

    def start_motion(self, result: dict):
        """Loop the item on the preview clip; the plain clip is one click away."""
        if not self.item or result.get("key") != self.item["key"] or self.isHidden():
            return
        name = "overlay" if self.item["source"] == "overlays" else "effect"
        self.preview.start_clip(result, (f"{name} on", f"{name} off"))

    def attach_part(self):
        """Attach the chosen item, or only its part between [ and ]."""
        if self.item:
            part = self.preview.part()
            title = self.item["title"] + (f"  {part[0]:.2f}-{part[1]:.2f}s" if part else "")
            self.attach.emit(title, request_text(self.item, part))

    # Keys and closing

    def hide(self):
        self.media_page = None
        if hasattr(self, "watch"):  # The base class hides the panel before it is built.
            self.watch.stop()
            self.typing.stop()
            if self.card:
                self.cancelled.set()
                self.cancelled = Event()
            self.preview.stop()
            self.session.library.meaning.close()
        super().hide()

    def stop(self):
        """Finish background work before the window closes."""
        self.session.library.meaning.close()
        self.cancelled.set()
        for work in (self.catalog, self.motion, self.deep, self.pictures, self.items, self.recipes, self.waves):
            work.close()

    def eventFilter(self, watched, event):
        """Catch [ and ] before the list looks for a title and the search box types them."""
        if event.type() == QEvent.Type.KeyPress and self._mark_key(event, typing=watched is self.filter):
            return True
        return super().eventFilter(watched, event)

    def _mark_key(self, event, typing: bool = False) -> bool:
        # The same keys type letters on a Cyrillic layout, so the search box keeps those.
        keys = (event.key(),) if typing else (event.key(), latin_key(event))
        edge = next((i for i, key in enumerate((Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight)) if key in keys), None)
        return edge is not None and self.preview.mark(edge)

    def keyPressEvent(self, event):
        if self._mark_key(event):
            event.accept()
            return
        if event.key() == Qt.Key.Key_F and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.filter.setFocus()
            self.filter.selectAll()
            event.accept()
        elif event.key() == Qt.Key.Key_Space and not self.filter.hasFocus():  # In the filter it types a space.
            self.preview.toggle_play()
            event.accept()
        else:
            super().keyPressEvent(event)
