"""The panel that lists every edit: open, rename or delete one."""

import sys
import time
from typing import Callable, Optional

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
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
        self.warning = label("", AMBER, 12, wrap=True)
        self.warning.setTextFormat(Qt.TextFormat.PlainText)
        side.addWidget(self.warning)
        self.confirm, self.everything, self.keep = button("", RED), button("", RED), button("Keep it")
        self.confirm.clicked.connect(lambda: self.delete())
        self.everything.clicked.connect(lambda: self.delete(files=True))
        self.keep.clicked.connect(lambda: self.show_details())
        for widget in (self.confirm, self.everything, self.keep):
            side.addWidget(widget)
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
                            lambda result: self.rows or self.loaded(result), lambda _: None)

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
        self._ask(False)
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
        if found is None:
            return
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

    def _line(self, text: str, color: str, size: int):
        line = label("", color, size, wrap=True)
        line.setTextFormat(Qt.TextFormat.PlainText)
        line.setText(text)
        self.story.addWidget(line)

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

    def _ask(self, asking: bool):
        for widget in (self.warning, self.confirm, self.everything, self.keep):
            widget.setVisible(asking)
        for widget in (self.rename_button, self.files_button, self.delete_button, self.open_button):
            widget.setVisible(not asking)

    def ask_deletion(self):
        """Offer to delete the project alone or with its working files, and say what goes."""
        row = self.current()
        if not row:
            return
        self._ask(True)
        place = "Recycle Bin" if sys.platform == "win32" else "Trash"
        self.warning.setText(f"Delete \"{row['name']}\"? It moves to the {place}. Notes and history are deleted for good.")
        self.confirm.setText(f"Project only  ·  {count(row['versions'], 'version')}, {amount(row['size'])}")
        self.confirm.setToolTip("Footage, videos in output/final and working files stay.")
        self.everything.setText("Looking for working files...")
        self.everything.setToolTip("")
        self.everything.setEnabled(False)
        self.keep.setFocus()
        request = dict(action="project_files", path=row["live"], session=row["session"])
        self.background.call("project_files", lambda: self.session.execute(request),
                             lambda found: self._offer_files(row, found), lambda message: self._offer_files(row, None))

    def _offer_files(self, row: dict, found: Optional[dict]):
        now = self.current()
        if self.warning.isHidden() or not now or self.identity(now) != self.identity(row):
            return
        if not found or not found["size"]:
            self.everything.setText("No working files of its own found")
            self.everything.setToolTip("Other projects use them, or they were made before ClipFlow kept track.")
            return
        self.everything.setEnabled(True)
        if found["whole"]:
            self.everything.setText(f"Whole folder  ·  {amount(found['size'])}")
            self.everything.setToolTip(f"Everything in {found['whole']}.")
            self.warning.setText(f"{self.warning.text()} Whole folder moves all of {found['whole']} there, "
                                 "with its notes and any footage and finished videos in it.")
        else:
            self.everything.setText(f"Project and working files  ·  {amount(row['size'] + found['size'])}")
            self.warning.setText(f"{self.warning.text()} Working files are the audio, trials and drafts made for it.")
            self.everything.setToolTip("Only those in output/mcp that no other project uses. "
                                       "Footage and videos in output/final stay.")

    def delete(self, files: bool = False):
        row = self.current()
        if row and not self.warning.isHidden():  # One click, one deletion.
            self.show_details()
            self.status.setText(f"Deleting {row['name']}...")
            self._change("delete_project", row, files=files)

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
            if not self.warning.isHidden():
                self.show_details()  # Only a click deletes.
            elif editing:
                self._change("rename_project", self.current(), name=self.editor.text())
            else:
                self.activate()
        elif key == Qt.Key.Key_Escape and (editing or not self.warning.isHidden()):
            self.show_details()
            self.filter.setFocus()
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and not editing and self.projects.count():
            step = -1 if key == Qt.Key.Key_Up else 1
            self.projects.setCurrentRow(max(0, min(self.projects.count() - 1, self.projects.currentRow() + step)))
        else:
            super().keyPressEvent(event)
            return
        event.accept()
