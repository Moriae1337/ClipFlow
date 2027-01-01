"""The panel that lists every edit: open, rename or delete one."""

import time
from collections.abc import Iterator
from typing import Callable, Optional

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from clipflow.live.edits.projects import AGENT_ACTIVE
from clipflow.live.session import ReviewSession
from clipflow.live.window.panels.deletion_review import DeletionReview
from clipflow.live.window.ui.style import ACCENT, AMBER, DIM, SOFT, TEXT
from clipflow.live.window.ui.widgets import (
    Background,
    Panel,
    button,
    card,
    count,
    label,
    note_location,
    picture,
    reveal,
    selectable,
    tag,
    thumb,
    version_label,
)

CARD, SIDE = (112, 63), (340, 191)  # Picture sizes in the list and beside it.


def when(seconds: float) -> str:
    """Say a time the way people do: today and yesterday by name, then the date."""
    if not seconds:
        return ""
    moment = time.localtime(float(seconds))
    for days, name in ((0, "today"), (1, "yesterday")):
        if moment[:3] == time.localtime(time.time() - days * 86400)[:3]:
            return name + time.strftime(" %H:%M", moment)
    return f"{moment.tm_mday} " + time.strftime("%b %Y" if moment.tm_year != time.localtime().tm_year else "%b", moment)


def video_facts(video: Optional[dict]) -> str:
    """Word the length, picture size and frame rate of a video."""
    if not video:
        return ""
    whole, part = divmod(round(video["seconds"], 1), 60)
    length = f"{int(whole)}:{int(part):02d}" if whole else f"{part:g}s"
    return f"{length}  ·  {video['width']}×{video['height']}  ·  {round(video['fps'], 2):g} fps"


class ProjectsPanel(Panel):
    """List every edit once, with its picture, versions and notes; open, rename or delete the selected one.

    Opening the panel shows what it showed last time and reads everything again behind it. Only the parts that
    changed are drawn again, so it does not flicker.
    """

    def __init__(self, parent: QWidget, session: "ReviewSession", background: Background,
                 switched: Callable[[dict], None], delete_current: Callable) -> None:
        super().__init__("Projects", parent)
        self.session, self.background, self.switched = session, background, switched
        self.delete_current = delete_current
        self.rows: list[dict] = []
        self.details: dict[tuple, dict] = {}  # What the side shows for each edit.
        self.fresh: set[tuple] = set()  # The edits whose details were read since the list was.
        self.drawn: Optional[list[dict]] = None  # What the list, the picture and the story show now.
        self.pictured: Optional[str] = None
        self.previews: dict[tuple, Optional[str]] = {}
        self.posters: dict[tuple, QLabel] = {}
        self.told: Optional[tuple] = None
        self.filling = False
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("find a project")
        self.filter.textChanged.connect(self.fill)
        self.header.addSpacing(12)
        self.header.addWidget(self.filter, 1)
        body = QHBoxLayout()
        self.projects = selectable(QListWidget())
        self.projects.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.projects.currentRowChanged.connect(lambda _: None if self.filling else self.show_details())
        self.projects.itemDoubleClicked.connect(lambda _: self.activate())
        self.side = self._build_side()
        self.review = DeletionReview(self)
        body.addWidget(self.projects, 1)
        body.addSpacing(16)
        body.addWidget(self.side)
        self.layout_.addLayout(body, 1)
        self.status = label("", SOFT, wrap=True)
        self.layout_.addWidget(self.status)
        self.early = Background()  # Its own thread: other panels do not wait for it.
        bar = self.projects.verticalScrollBar()
        bar.valueChanged.connect(self._next_preview)
        bar.rangeChanged.connect(self._next_preview)

    def _build_side(self) -> QWidget:
        """Make the column about the selected project."""
        column = QWidget()
        column.setFixedWidth(340)
        column.hide()  # Its buttons mean nothing until a project is selected.
        side = QVBoxLayout(column)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        self.picture = QHBoxLayout()
        side.addLayout(self.picture)
        self.name = label("", TEXT, 17, wrap=True)
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        side.addWidget(self.name)
        self.editor = QLineEdit()
        self.editor.setMaxLength(70)
        self.editor.hide()
        side.addWidget(self.editor)
        self.facts = label("", SOFT, 12, wrap=True)
        self.facts.setTextFormat(Qt.TextFormat.PlainText)
        side.addWidget(self.facts)
        self.story_scroll = self._build_story()
        side.addWidget(self.story_scroll, 1)
        self.open_button = button("Open", ACCENT)
        self.open_button.clicked.connect(lambda: self.activate())
        side.addWidget(self.open_button)
        more = QHBoxLayout()
        self.rename_button, self.files_button, self.delete_button = button("Rename"), button("Show files"), button("Delete")
        self.rename_button.clicked.connect(self.rename)
        self.files_button.clicked.connect(self.show_files)
        self.delete_button.clicked.connect(self.ask_deletion)
        for widget in (self.rename_button, self.files_button, self.delete_button):
            more.addWidget(widget)
        side.addLayout(more)
        side.addStretch()
        return column

    def _build_story(self) -> QScrollArea:
        """Make the scrolled history of the selected project."""
        story = QWidget()
        self.story = QVBoxLayout(story)
        self.story.setContentsMargins(0, 4, 8, 0)
        self.story.setSpacing(4)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(story)
        scroll.viewport().setAutoFillBackground(False)
        story.setAutoFillBackground(False)  # setWidget turns it on; the panel's own color shows through.
        scroll.hide()
        return scroll

    def prepare(self) -> None:
        """Read the projects once in the background; opening the panel then shows them at once."""
        if not self.rows:
            self.early.call("projects", lambda: self.session.execute(dict(action="projects")),
                            lambda result: None if self.rows else self.loaded(result), self.status.setText)

    def stop(self) -> None:
        """Stop reading before the window closes."""
        self.early.close()

    def open(self) -> None:
        """Show the panel and read the edits again."""
        self.editor.hide()
        self.name.show()
        if not self.rows:
            self.status.setText("Reading projects...")
        super().open()
        if "projects" not in self.early.handlers:
            self.background.call("projects", lambda: self.session.execute(dict(action="projects")), self.loaded,
                                 self.status.setText)
        self._next_preview()
        self.filter.setFocus()

    def loaded(self, result: dict) -> None:
        """Draw the edits that were read."""
        self.fresh.clear()
        # What needs the person comes first; the rest stays newest first.
        self.rows = sorted(result["projects"], key=lambda r: (not r["current"], not self.working(r), not r["to_check"]))
        keys = {self._preview_key(row) for row in self.rows}
        self.previews = {key: path for key, path in self.previews.items() if key in keys and path}
        missing = [r for r in result["requirements"] if not r["ok"]]
        messages = [f"{r['name']} missing. {r['fix']}" for r in missing]
        if not self.rows:
            messages.insert(0, "No projects yet.")
        self.status.setText(" ".join(messages))
        self.fill()
        self._settle()

    def fill(self) -> None:
        """Draw the list again if any card in it would look different."""
        text = self.filter.text().strip().casefold()
        rows = [row for row in self.rows if text in f"{row['name']} {row['place']}".casefold()]
        # The agent's last sign of life changes all the time; a card shows only whether it is working.
        looks = [dict(row, agent=self.working(row), versions_label=self.versions(row)) for row in rows]
        if looks == self.drawn:
            for place, row in enumerate(rows):
                self.projects.item(place).setData(Qt.ItemDataRole.UserRole, row)
        else:
            self._draw(rows)
            self.drawn = looks
        self.show_details()

    def _draw(self, rows: list[dict]) -> None:
        selected, bar = self.current(), self.projects.verticalScrollBar()
        position = bar.value()
        self.filling = True  # Rows come and go below; the side follows once, at the end.
        self.projects.setUpdatesEnabled(False)
        self.posters.clear()
        self.projects.clear()
        for row in rows:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, row)
            item.setSizeHint(QSize(0, 78))
            self.projects.addItem(item)
            self.projects.setItemWidget(item, self._card(row))
            if (selected and self.identity(row) == self.identity(selected)) or (not selected and row["current"]):
                self.projects.setCurrentItem(item)
        if self.projects.currentRow() < 0 and self.projects.count():
            self.projects.setCurrentRow(0)
        self.projects.doItemsLayout()
        bar.setValue(position)
        if self.projects.currentItem():
            self.projects.scrollToItem(self.projects.currentItem())
        self.projects.setUpdatesEnabled(True)
        self.filling = False

    def _card(self, row: dict) -> QWidget:
        attention = self.working(row) or row["to_check"]
        frame, line = card(ACCENT if row["current"] else AMBER if attention else "#23292C")
        key = self._preview_key(row)
        self.posters[key] = thumb(self.previews.get(key), *CARD)
        line.addWidget(self.posters[key])
        column = QVBoxLayout()
        column.setSpacing(3)
        name = label(row["name"], TEXT, 15)
        name.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(name)
        column.addWidget(label(self.versions(row), DIM, 12))
        line.addLayout(column, 1)
        for shown, text, color in ((row["waiting"], f"{row['waiting']} waiting for agent", None),
                                   (row["to_check"], f"{row['to_check']} to check", AMBER),
                                   (self.working(row), "agent working", AMBER), (row["current"], "open now", ACCENT)):
            if shown:
                line.addWidget(tag(text, "#0C0D0F", color) if color else tag(text), 0, Qt.AlignmentFlag.AlignVCenter)
        return frame

    @staticmethod
    def working(row: dict) -> bool:
        """Tell whether the agent works in an edit."""
        return bool(row["agent"]) and time.time() - row["agent"] < AGENT_ACTIVE

    @staticmethod
    def identity(row: dict) -> tuple:
        """Identify an edit by its folder and session."""
        return row["live"], row["session"]

    @staticmethod
    def versions(row: dict) -> str:
        """Describe how many versions an edit has and when it changed."""
        if row["kind"] == "unreadable":
            return "cannot be read"
        if not row["versions"]:
            return "no finished version yet"
        return f"{count(row['versions'], 'version')}  ·  {when(row['modified'])}"

    def current(self) -> Optional[dict]:
        """Return the selected edit, or None."""
        item = self.projects.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    @staticmethod
    def _preview_key(row: dict) -> tuple:
        return row["live"], row["session"], row["latest"], row["modified"], row.get("size")

    def _visible_rows(self) -> Iterator[dict]:
        """Yield the selection first, even when its card is outside the viewport."""
        row = self.current()
        if row:
            yield row
        first = max(0, self.projects.indexAt(QPoint(1, 1)).row())
        for index in range(first, self.projects.count()):
            item = self.projects.item(index)
            if not self.projects.visualItemRect(item).intersects(self.projects.viewport().rect()):
                break
            if index != self.projects.currentRow():
                yield item.data(Qt.ItemDataRole.UserRole)

    def _next_preview(self) -> None:
        """Recheck the selection and viewport after each frame so scrolling leaves no queue."""
        if self.filling or self.review.removing or not self.isVisible() or "project_preview" in self.early.handlers:
            return
        row = next((r for r in self._visible_rows() if r["latest"] and self._preview_key(r) not in self.previews), None)
        if not row:
            return
        key = self._preview_key(row)
        request = dict(action="project_preview", path=row["live"], session=row["session"], latest=row["latest"])

        def read():
            path = self.session.execute(request)
            if path:
                picture(path, *CARD)
                picture(path, *SIDE)
            return path

        self.early.call("project_preview", read, lambda path: self._preview_ready(key, path),
                        lambda _: self._preview_ready(key, None))

    def _preview_ready(self, key: tuple, path: Optional[str]) -> None:
        if key in self.posters:
            self.previews[key] = path
            if path:
                self.posters[key].setPixmap(QPixmap.fromImage(picture(path, *CARD)))
                row = self.current()
                if row and self._preview_key(row) == key:
                    self._show_picture(path)
        self._next_preview()

    def _show_picture(self, path: Optional[str]) -> None:
        if not self.picture.count() or path != self.pictured:
            self.pictured = path
            if (item := self.picture.takeAt(0)) and (old := item.widget()):
                old.hide()
                old.deleteLater()
            self.picture.addWidget(thumb(path, *SIDE))

    def show_details(self) -> None:
        """Describe the selected edit."""
        row = self.current()
        self.editor.hide()
        self.side.setVisible(row is not None)
        if row is None:
            return
        self._show_picture(self.previews.get(self._preview_key(row)))
        self._next_preview()
        self.name.setText(row["name"])
        self.name.show()
        self.show_story(row)
        saved = row["session"] is not None
        self.open_button.setVisible(not row["current"])
        self.rename_button.setVisible(saved)
        self.files_button.setVisible(bool(row["latest"]))
        self.files_button.setToolTip(row["place"])
        self.delete_button.setVisible(saved)
        busy = "The agent is working on this project." if self.working(row) else ""
        self.delete_button.setEnabled(not busy)
        self.delete_button.setToolTip(busy)

    def show_story(self, row: dict) -> None:
        """Show what the list cannot say: the video, its last change and the notes to check."""
        key = self.identity(row)
        found = self.details.get(key)
        if key not in self.fresh:
            request = dict(action="project_details", path=row["live"], session=row["session"])
            self.background.call("project_details", lambda: self.session.execute(request),
                                 lambda result: self._read(row, result), self.status.setText)
        story = (key, found, row["to_check"], row["kind"])
        if self.told == story:
            return
        self.told = story
        while (item := self.story.takeAt(0)) is not None:
            if widget := item.widget():
                widget.hide()
                widget.deleteLater()
        self.facts.setText(row["place"] if row["kind"] == "unreadable" else video_facts(found and found["video"]))
        self.facts.setVisible(bool(self.facts.text()))
        if not found or not (found["why"] or found["notes"]):
            self.story_scroll.hide()
            return
        self.story_scroll.show()
        if found["why"]:
            self._line(f"LAST VERSION  {version_label(found['version'])}", ACCENT, 11)
            self._line(found["why"], TEXT, 12)
            self.story.addSpacing(10)
        if found["notes"]:
            more = row["to_check"] - len(found["notes"])
            self._line("TO CHECK" + (f"  {len(found['notes'])} of {row['to_check']}" if more > 0 else ""), AMBER, 11)
        for one in found["notes"]:
            self._line(f"{note_location(one, one['version'])}  {one['text']}", TEXT, 12)
            if one["reply"]:
                self._line(f"agent > {one['reply']}", SOFT, 12)
            self.story.addSpacing(6)
        self.story.addStretch(1)
        height = self.story.totalHeightForWidth(self.side.width())
        self.story_scroll.setMaximumHeight(height + 2 * self.story_scroll.frameWidth())

    def _line(self, text: str, color: str, size: int) -> None:
        line = label("", color, size, wrap=True)
        line.setTextFormat(Qt.TextFormat.PlainText)
        line.setText(text)
        self.story.addWidget(line)
        line.show()  # Include newly added labels in the height before the next layout pass.

    def _read(self, row: dict, result: dict) -> None:
        key = self.identity(row)
        self.details[key] = result
        self.fresh.add(key)  # Only now: a newer request may have dropped an earlier answer.
        current = self.current()
        if current and self.identity(current) == key:
            self.show_story(current)
            self._settle()

    def rename(self) -> None:
        """Show the field for a new name."""
        row = self.current()
        if row and row["session"]:
            self.editor.setText(row["name"])
            self.name.hide()
            self.editor.show()
            self.editor.selectAll()
            self.editor.setFocus()

    def show_files(self) -> None:
        """Open the edit's folder."""
        row = self.current()
        if row and row["latest"]:
            reveal(row["latest"])

    def ask_deletion(self) -> None:
        """Review the selected project before any files move."""
        row = self.current()
        if row and self.delete_button.isEnabled():
            self.review.start(row)

    def _change(self, action: str, row: dict, **values) -> None:
        request = dict(action=action, path=row["live"], session=row["session"], **values)
        self.background.call("projects", lambda: self.session.execute(request), self.loaded, self.status.setText)
        self.filter.setFocus()

    def activate(self) -> None:
        """Open the selected edit; new versions go to it unless the agent is working in another one."""
        row = self.current()
        if not row:
            return
        if row["current"]:
            self.hide()
            self.closed.emit()
            return
        request = dict(action="switch", path=row["live"], session=row["session"])
        self.status.setText(f"Opening {row['name']}...")

        def done(result):
            self.hide()
            self.switched(result)

        self.background.call("switch", lambda: self.session.execute(request), done, self.status.setText)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key, editing = event.key(), not self.editor.isHidden()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            row = self.current()
            if editing and row:
                self._change("rename_project", row, name=self.editor.text())
            else:
                self.activate()
        elif key == Qt.Key.Key_Escape and editing:
            self.show_details()
            self.filter.setFocus()
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and not editing and self.projects.count():
            step = -1 if key == Qt.Key.Key_Up else 1
            self.projects.setCurrentRow(max(0, min(self.projects.count() - 1, self.projects.currentRow() + step)))
        else:
            super().keyPressEvent(event)
            return
        event.accept()
