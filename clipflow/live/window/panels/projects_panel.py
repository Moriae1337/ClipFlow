"""The panel that lists every edit: open, rename or delete one."""

import sys
import time
from typing import Callable, Optional

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from clipflow.live.projects import AGENT_ACTIVE
from clipflow.live.window.panels.notes import version_label
from clipflow.live.window.widgets import (
    AMBER,
    DIM,
    GREEN,
    RED,
    SOFT,
    TEXT,
    Background,
    Panel,
    amount,
    button,
    card,
    count,
    label,
    picture,
    reveal,
    selectable,
    tag,
    thumb,
)

CARD, SIDE = (112, 63), (340, 191)  # Picture sizes in the list and beside it.


def when(seconds) -> str:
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

    def __init__(self, parent, session, background: Background, switched: Callable[[dict], None]):
        super().__init__("Projects", parent)
        self.session, self.background, self.switched = session, background, switched
        self.rows: list[dict] = []
        self.details: dict[tuple, dict] = {}  # What the side shows for each edit.
        self.fresh: set[tuple] = set()  # The edits whose details were read since the list was.
        self.drawn: Optional[list[dict]] = None  # What the list, the picture and the story show now.
        self.pictured: Optional[str] = None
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
        self.projects.currentRowChanged.connect(lambda _: self.filling or self.show_details())
        self.projects.itemDoubleClicked.connect(lambda _: self.activate())
        self.side = QWidget()
        self.side.setFixedWidth(340)
        self.side.hide()  # Its buttons mean nothing until a project is selected.
        side = QVBoxLayout(self.side)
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
        self.story_scroll = scroll
        scroll.hide()
        side.addWidget(scroll, 1)
        self.open_button = button("Open", GREEN)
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
        self.review = _DeletionReview(self)
        body.addWidget(self.projects, 1)
        body.addSpacing(16)
        body.addWidget(self.side)
        self.layout_.addLayout(body, 1)
        self.status = label("", SOFT, wrap=True)
        self.layout_.addWidget(self.status)
        self.early = Background()  # Its own thread: other panels do not wait for it.
        self.ahead = QTimer(self)
        self.ahead.setSingleShot(True)
        self.ahead.timeout.connect(self.prepare)
        self.ahead.start(500)

    def prepare(self):
        """Read the projects once in the background; opening the panel then shows them at once."""
        if not self.rows:
            self.early.call("projects", lambda: self._read_list(dict(action="projects")),
                            lambda result: self.rows or self.loaded(result), self.status.setText)

    def stop(self):
        """Stop reading before the window closes."""
        self.ahead.stop()
        self.early.close()

    def _read_list(self, request: dict) -> dict:
        """Run a request that answers with the projects and read their pictures too, off the window's thread."""
        result = self.session.execute(request)
        for row in result["projects"]:
            if row.get("thumb"):
                picture(row["thumb"], *CARD)
                picture(row["thumb"], *SIDE)
        return result

    def open(self):
        self.editor.hide()
        self.name.show()
        if not self.rows:
            self.status.setText("Reading projects...")
        self.ahead.stop()
        super().open()
        if "projects" not in self.early.handlers:
            self.background.call("projects", lambda: self._read_list(dict(action="projects")), self.loaded,
                                 self.status.setText)
        self.filter.setFocus()

    def loaded(self, result):
        self.fresh.clear()
        # What needs the person comes first; the rest stays newest first.
        self.rows = sorted(result["projects"], key=lambda r: (not r["current"], not self.working(r), not r["to_check"]))
        missing = [r for r in result["requirements"] if not r["ok"]]
        self.status.setText("; ".join(f"{r['name']} missing. {r['fix']}" for r in missing))
        self.fill()
        self._settle()

    def fill(self):
        """Draw the list again if any card in it would look different."""
        text = self.filter.text().strip().casefold()
        rows = [row for row in self.rows if text in f"{row['name']} {row['place']}".casefold()]
        # The agent's last sign of life changes all the time; a card shows only whether it is working.
        looks = [dict(row, agent=self.working(row), modified=self.versions(row)) for row in rows]
        if looks == self.drawn:
            for place, row in enumerate(rows):
                self.projects.item(place).setData(Qt.ItemDataRole.UserRole, row)
        else:
            self._draw(rows)
            self.drawn = looks
        self.show_details()

    def _draw(self, rows: list[dict]):
        selected, bar = self.current(), self.projects.verticalScrollBar()
        position = bar.value()
        self.filling = True  # Rows come and go below; the side follows once, at the end.
        self.projects.setUpdatesEnabled(False)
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
        frame, line = card(GREEN if row["current"] else AMBER if attention else "#23292C")
        line.addWidget(thumb(row.get("thumb"), *CARD))
        column = QVBoxLayout()
        column.setSpacing(3)
        name = label(row["name"], TEXT, 15)
        name.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(name)
        column.addWidget(label(self.versions(row), DIM, 12))
        line.addLayout(column, 1)
        for shown, text, color in ((row["waiting"], f"{row['waiting']} waiting for agent", None),
                                   (row["to_check"], f"{row['to_check']} to check", AMBER),
                                   (self.working(row), "agent working", AMBER), (row["current"], "open now", GREEN)):
            if shown:
                line.addWidget(tag(text, "#0C0D0F", color) if color else tag(text), 0, Qt.AlignmentFlag.AlignVCenter)
        return frame

    @staticmethod
    def working(row: dict) -> bool:
        return bool(row["agent"]) and time.time() - row["agent"] < AGENT_ACTIVE

    @staticmethod
    def identity(row: dict) -> tuple:
        return row["live"], row["session"]

    @staticmethod
    def versions(row: dict) -> str:
        if row["kind"] == "unreadable":
            return "cannot be read"
        if not row["versions"]:
            return "no finished version yet"
        return f"{count(row['versions'], 'version')}  ·  {when(row['modified'])}"

    def current(self) -> Optional[dict]:
        item = self.projects.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def show_details(self):
        row = self.current()
        self.editor.hide()
        self.side.setVisible(row is not None)
        if row is None:
            return
        if not self.picture.count() or row.get("thumb") != self.pictured:
            self.pictured = row.get("thumb")
            if self.picture.count():
                old = self.picture.takeAt(0).widget()
                old.hide()
                old.deleteLater()
            self.picture.addWidget(thumb(self.pictured, *SIDE))
        self.name.setText(row["name"])
        self.name.show()
        self.show_story(row)
        saved = row["session"] is not None
        self.open_button.setVisible(not row["current"])
        self.rename_button.setVisible(saved)
        self.files_button.setVisible(bool(row["latest"]))
        self.files_button.setToolTip(row["place"])
        self.delete_button.setVisible(saved)
        busy = "Open another project first." if row["current"] else \
            "The agent is working on this project." if self.working(row) else ""
        self.delete_button.setEnabled(not busy)
        self.delete_button.setToolTip(busy)

    def show_story(self, row: dict):
        """Show what the list cannot say: the video, its last change and the notes to check."""
        key = self.identity(row)
        found = self.details.get(key)
        if key not in self.fresh:
            request = dict(action="project_details", path=row["live"], session=row["session"])
            self.background.call("project_details", lambda: self.session.execute(request),
                                 lambda result: self._read(row, result), self.status.setText)
        if self.told == (key, found, row["to_check"], row["kind"]):
            return
        self.told = (key, found, row["to_check"], row["kind"])
        while (item := self.story.takeAt(0)) is not None:
            if widget := item.widget():
                widget.hide()
                widget.deleteLater()
        note = {"previews": "Opening turns its finished previews into versions.", "unreadable": row["place"]}
        self.facts.setText("\n".join(filter(None, [video_facts(found and found["video"]), note.get(row["kind"])])))
        self.facts.setVisible(bool(self.facts.text()))
        if not found or not (found["why"] or found["notes"]):
            self.story_scroll.hide()
            return
        self.story_scroll.show()
        if found["why"]:
            self._line(f"LAST VERSION  {version_label(found['version'])}", GREEN, 11)
            self._line(found["why"], TEXT, 12)
            self.story.addSpacing(10)
        if found["notes"]:
            more = row["to_check"] - len(found["notes"])
            self._line("TO CHECK" + (f"  {len(found['notes'])} of {row['to_check']}" if more > 0 else ""), AMBER, 11)
        for one in found["notes"]:
            last = f"-{one['end_frame']}" if one["end_frame"] != one["frame"] else ""
            self._line(f"{version_label(one['version'])}  F{one['frame']}{last}  {one['text']}", TEXT, 12)
            if one["reply"]:
                self._line(f"agent > {one['reply']}", SOFT, 12)
            self.story.addSpacing(6)
        self.story.addStretch(1)
        height = self.story.totalHeightForWidth(self.side.width())
        self.story_scroll.setMaximumHeight(height + 2 * self.story_scroll.frameWidth())

    def _line(self, text: str, color: str, size: int):
        line = label("", color, size, wrap=True)
        line.setTextFormat(Qt.TextFormat.PlainText)
        line.setText(text)
        self.story.addWidget(line)
        line.show()  # Include newly added labels in the height before the next layout pass.

    def _read(self, row: dict, result: dict):
        self.details[self.identity(row)] = result
        self.fresh.add(self.identity(row))  # Only now: a newer request may have dropped an earlier answer.
        current = self.current()
        if current and self.identity(current) == self.identity(row):
            self.show_story(current)
            self._settle()

    def rename(self):
        row = self.current()
        if row and row["session"]:
            self.editor.setText(row["name"])
            self.name.hide()
            self.editor.show()
            self.editor.selectAll()
            self.editor.setFocus()

    def show_files(self):
        row = self.current()
        if row and row["latest"]:
            reveal(row["latest"])

    def ask_deletion(self):
        """Review the selected project before any files move."""
        row = self.current()
        if row and self.delete_button.isEnabled():
            self.review.start(row)

    def _change(self, action: str, row: dict, **values):
        request = dict(action=action, path=row["live"], session=row["session"], **values)
        self.background.call("projects", lambda: self._read_list(request), self.loaded, self.status.setText)
        self.filter.setFocus()

    def activate(self):
        """Open the selected edit; new versions go to it unless the agent is working in another one."""
        row = self.current()
        if not row:
            return
        if row["current"]:
            self.hide()
            self.closed.emit()
            return
        action = "resume" if row["session"] else "switch"
        request = dict(action=action, path=row["live"], session=row["session"])
        self.status.setText(f"Opening {row['name']}...")

        def done(result):
            self.hide()
            self.switched(result)

        self.background.call("switch", lambda: self.session.execute(request), done, self.status.setText)

    def keyPressEvent(self, event):
        key, editing = event.key(), not self.editor.isHidden()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if editing:
                self._change("rename_project", self.current(), name=self.editor.text())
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


class _DeletionReview(QDialog):
    """Keep the confirmation tied to the edit and paths the user reviewed."""

    def __init__(self, panel: ProjectsPanel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("Review project deletion")
        self.setStyleSheet("QDialog { background: #0C0D0F; } QPlainTextEdit { background: #15191B; border: none; }")
        self.setFixedWidth(540)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        self.title = label("", TEXT, 17, wrap=True)
        self.summary = label("", GREEN, wrap=True)
        self.toggle = button("Show files", SOFT)
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self._expand)
        self.details = QWidget()
        details = QVBoxLayout(self.details)
        details.setContentsMargins(0, 0, 0, 0)
        self.details.hide()
        self.paths = QPlainTextEdit()
        self.paths.setFixedHeight(180)
        self.paths.setReadOnly(True)
        self.paths.setTabChangesFocus(True)
        self.warning = label("", AMBER, wrap=True)
        self.warning.setMinimumHeight(3 * self.warning.fontMetrics().lineSpacing())
        self.check = button("Check for additional folders", SOFT)
        self.retry_extra = False
        self.check.clicked.connect(lambda: self.scan(self.retry_extra))
        self.include = QCheckBox()
        self.include.toggled.connect(self.describe)
        for caption in (self.title, self.summary, self.warning):
            caption.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(caption)
        layout.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignLeft)
        for widget in (self.paths, self.check, self.include):
            details.addWidget(widget)
        layout.addWidget(self.details)
        actions = QHBoxLayout()
        self.keep = button("Cancel")
        self.keep.clicked.connect(self.reject)
        self.confirm = button("Delete project", RED)
        self.confirm.clicked.connect(self.remove)
        actions.addStretch()
        actions.addWidget(self.keep)
        actions.addWidget(self.confirm)
        layout.addLayout(actions)
        for control in (self.keep, self.confirm, self.check, self.toggle):
            control.setAutoDefault(False)

    def _expand(self, expanded: bool):
        if not expanded:
            self.include.setChecked(False)
        self.details.setVisible(expanded)
        self.toggle.setText("Hide files" if expanded else "Show files")
        self._fit_height()

    def _fit_height(self):
        # Release the expanded minimum height before shrinking the dialog.
        self.layout().activate()
        self.resize(self.width(), self.layout().totalHeightForWidth(self.width()))

    def start(self, row: dict):
        self.row = row
        self.title.setText(f'Delete "{row["name"]}"?')
        self.include.blockSignals(True)
        self.include.setChecked(False)
        self.include.blockSignals(False)
        self.toggle.setChecked(False)
        self.include.hide()
        self.check.hide()
        self.warning.clear()
        self.check.setText("Check for additional folders")
        self._fit_height()
        self.open()
        self.keep.setFocus()
        self.scan(False)

    def scan(self, extra: bool):
        self.confirm.setEnabled(False)
        self.check.hide()
        self.summary.setText("Checking for additional folders..." if extra else "Checking project files...")
        if not extra:
            self.paths.clear()
            self.warning.clear()
        request = dict(action="project_files", path=self.row["live"], session=self.row["session"], files=extra)

        def ready(result):
            self.plan = result
            self.retry_extra = True
            if result["folders"]:
                self.include.setText("Include the entire folder and all its contents" if result["whole"]
                                     else "Include the listed working folders and their contents")
                self.include.show()
            elif extra:
                self.check.setText("No additional folders found")
                self.check.setEnabled(False)
                self.check.show()
            else:
                self.check.setEnabled(True)
                self.check.show()
            self.describe()

        def failed(message):
            if extra:
                self.describe()
                self.warning.setText(f"{self.warning.text()}\nCould not check additional folders. {message}")
            else:
                self.summary.setText("Could not check project files")
                self.warning.setText(message)
            self.check.setEnabled(True)
            self.check.setText("Retry check")
            self.check.show()
            self.toggle.setChecked(True)
            self._fit_height()

        self.retry_extra = extra
        self.panel.background.call("project_files", lambda: self.panel.session.execute(request), ready, failed)

    def describe(self):
        plan = self.plan
        include = self.include.isChecked()
        whole = include and plan["whole"]
        place = "Recycle Bin" if sys.platform == "win32" else "Trash"
        size = plan["extra"] if whole else plan["size"] + (plan["extra"] if include else 0)
        versions = count(len(plan["videos"]), "version")
        self.summary.setText(f"{'Entire folder' if whole else versions}  ·  {amount(size)}")
        lines = []
        if not whole:
            lines.extend([versions, *plan["videos"]])
            if plan["metadata"]:
                lines.extend(["", "Version metadata", *plan["metadata"]])
        if plan["folders"]:
            heading = "Entire folder" if plan["whole"] else "Working folders"
            lines.extend(["", heading + (" (included)" if include else " (kept)"), *plan["folders"]])
        self.paths.setPlainText("\n".join(lines).strip())
        scope = "Versions and working folders" if include else "Versions"
        self.warning.setText(
            f"The entire folder will move to the {place}, including source footage, exports, notes and history."
            if whole else
            f"{scope} will move to the {place}.\n"
            "Notes and history will be permanently deleted.\n"
            "Original files and exports will stay."
        )
        self.confirm.setText("Move entire folder to " + place if whole else
                             "Delete project and working folders" if include else "Delete project")
        self.confirm.setEnabled(True)
        self._fit_height()

    def remove(self):
        row = self.row
        files = self.include.isChecked()
        self.accept()
        self.panel.status.setText(f"Deleting {row['name']}...")
        expected = self.plan if files else dict(self.plan, folders=[], whole=None, extra=0)
        self.panel._change("delete_project", row, files=files, expected=expected)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.reject()
        else:
            super().keyPressEvent(event)
