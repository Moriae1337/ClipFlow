"""The changes tab (D): every version with what changed in it and, folded, what the agent did for it."""

import time
from html import escape
from typing import Optional

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from clipflow.live import activity, journal
from clipflow.live.feedback import answered
from clipflow.live.reasons import reasons
from clipflow.live.version_changes import changes_between
from clipflow.live.window.panels.notes import (
    AMBER,
    CHANGE,
    DIM,
    GREEN,
    RED,
    STATUS_COLORS,
    TEXT,
    version_label,
)

AGENT = "#AFA9EC"  # The agent's own words: a different colour from ClipFlow's facts.
# How an agent action ended: colour and word. Successful ones need no word.
ENDS = dict(done=(DIM, ""), working=(AMBER, "working"), unfinished=(DIM, "no result"), cancelled=(DIM, "cancelled"))
BROAD = frozenset(("grade", "look", "sound"))  # Usually long: drawn faint on the rail.


def change_row(change: dict) -> str:
    """One list line: start time, area and ClipFlow's description."""
    return f"{change['start']:6.2f}s   {change['area']:<10}  {change['text']}"


def answer_row(answer: dict) -> str:
    """One list line for a user note this version answers: where, the note, the status and the reply."""
    where = f"{answer['seconds']:6.2f}s" if answer.get("seconds") is not None else "   --  "
    status = answer["status"].replace("_", " ")
    return f"{where}   \u21a9 your note  \u201c{answer['text']}\u201d  \u00b7 {status} \u2014 {answer['reply']}"


def took(ms: int) -> str:
    """A duration people read at a glance; under a second it says nothing."""
    seconds = round(ms / 1000)
    return "" if ms < 1000 else f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60:02d} s"


def action_row(entry: dict, version: str = "") -> str:
    """One list line for an agent action: clock time, what, how often, how long and how it ended."""
    parts = [entry["text"] + (f"  \u00d7{entry['count']}" if entry["count"] > 1 else "")]
    parts += [part for part in (f"\u2192 {version}" if version else "", took(entry["ms"]),
                                ENDS.get(entry["phase"], (RED, entry["phase"]))[1], entry["note"]) if part]
    return f"{time.strftime('%H:%M', time.localtime(entry['at']))}   " + "  \u00b7  ".join(parts)


def summary(entries: list[dict]) -> str:
    """The folded line over a group of agent actions."""
    total = sum(entry["count"] for entry in entries)
    failed = sum(entry["count"] for entry in entries if entry["phase"] not in ENDS)
    parts = [f"{total} agent action{'s' if total != 1 else ''}", took(sum(entry["ms"] for entry in entries)),
             f"{failed} not successful" if failed else ""]
    return "  \u00b7  ".join(part for part in parts if part)


class ChangePanel(QFrame):
    """List the versions in order, newest at the bottom; the one on screen shows its changes and picking a row goes there.

    User notes this version answers come first, so a viewer sees what changed because of them. Agent actions
    belong to the version published after them and stay folded until their line is clicked.
    """

    opened = Signal(int, object)  # A version's index, and seconds on it or None.
    wanted = Signal(str, str, str)  # A search result's Library tab, title and id.

    def __init__(self, viewer=None):
        super().__init__()
        self.viewer = viewer
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self._compare)
        self.answered_in: dict[str, str] = {}
        self.setStyleSheet(f"ChangePanel {{ border-left: 2px solid {CHANGE}; }}"
                           f" QListWidget {{ background: #15181A; border: none; color: {TEXT}; }}"
                           f" QListWidget::item:selected {{ background: #1F3A33; color: white; }}")
        self.changes: Optional[list[dict]] = None
        self.answers: list[dict] = []
        self.version: Optional[int] = None  # The version on screen, which the changes and answers are of.
        self.entries: list[dict] = []
        self.versions: dict[str, int] = {}  # Snapshot key -> version index.
        self.unfolded: set[Optional[str]] = set()  # Versions whose agent actions show; None is work since the last one.
        self.searches: set[float] = set()  # Start times of the searches whose results show.
        self.read: Optional[tuple] = None  # The state of the journal and versions shown now.
        self.marked: Optional[int] = None  # The version the list was last scrolled for.
        self.rows: list[tuple] = []  # What a click on each list row does: a verb and its values.
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 4, 4)
        column.setSpacing(3)
        header = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {CHANGE};")
        self.title.setWordWrap(True)
        close = QPushButton("close")
        close.setToolTip("D or Esc")
        close.clicked.connect(self.toggle)
        header.addWidget(self.title, 1)
        header.addWidget(close)
        column.addLayout(header)
        self.list = QListWidget()
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # The player keeps the keyboard.
        self.list.setMaximumHeight(220)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(self._clicked)
        column.addWidget(self.list)
        self.reasons = QLabel()
        self.reasons.setWordWrap(True)
        self.reasons.setTextFormat(Qt.TextFormat.RichText)
        self.reasons.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reasons.setStyleSheet(f"color: {AGENT}; padding-top: 4px;")
        self.reasons.hide()
        column.addWidget(self.reasons)
        self.hide()

    def show_reasons(self, items: list[dict]):
        """Show what the agent said about this version: why it made it and what it checked."""
        lines = []
        for item in items:
            stage = escape(str(item.get("stage") or ""))
            if item["kind"] == "made":
                head = f"<b>agent &rsaquo; why ({stage})</b>"
                said = escape(item["intent"]) + " &mdash; " if item.get("intent") else ""
            else:
                head = f"agent &rsaquo; checked {stage}"
                said = ""
            notes = "".join(f"<br>&nbsp;&nbsp;&middot; {escape(note)}" for note in item.get("notes", []))
            lines.append(f"{head}: {said}{escape(item.get('text') or '')}{notes}")
        self.reasons.setText("<br>".join(lines))
        self.reasons.setVisible(bool(lines))

    def show_answered(self, found: dict):
        self.answered_in = found
        self.show_answers()
        if self.answers:
            self.viewer.changes_button.setStyleSheet(f"color: {CHANGE};")

    def load(self):
        """Compare the shown version's saved plan with the previous version's, off the UI thread."""
        if self.viewer.current is None:
            return
        index = self.viewer.version_index(self.viewer.current["id"])
        if index is None:
            return
        self.changes, self.answers, self.version = None, [], index
        self.title.setText(f"{version_label(index)}: comparing with the previous version...")
        self.show_reasons([])
        self._fill()
        if index > 0 and self.isHidden():
            # Skip full video comparisons for versions the viewer just passes through.
            self.delay.start(350)
        else:
            self._compare()

    def _compare(self):
        if self.viewer.current is None:
            return
        paths = [item["path"] for item in self.viewer.items]
        path = self.viewer.current["path"]
        if path not in paths:
            return
        index = paths.index(path)
        folder, viewed = self.viewer.session.folder, self.viewer.session.viewed

        def work():
            said = reasons(folder, viewed).get(activity.revision_key(path), [])
            return index, changes_between(paths, index), said, answered(folder, viewed)

        self.viewer.run_job("changes", work, self._loaded)

    def load_history(self):
        if self.isHidden():
            return
        folder, session = self.viewer.session.folder, self.viewer.session.viewed
        versions = self.viewer.version_keys()
        read = (journal.stamp(folder), session, tuple(versions))
        if read != self.read:
            self.read = read
            self.viewer.run_job("history", lambda: journal.entries(folder, session),
                                lambda found: self.show_history(found, versions))

    def _loaded(self, result):
        index, found, said, self.answered_in = result
        changes = self.changes = found["changes"]
        self.version = index
        title = version_label(index)
        if index == 0:
            text = f"{title} is the first version: nothing to compare with."
        else:
            prefix = f"{title} vs {version_label(index - 1)}: "
            if changes is None:
                text = prefix + "could not compare these versions."
            elif found["method"] == "pictures":
                count = f"{len(changes)} places where the picture differs" if changes else "the pictures look the same"
                text = prefix + count + ". Compared by picture only (no project saved): what changed and the sound are not known."
            elif changes:
                text = prefix + f"{len(changes)} changes, found by ClipFlow"
            else:
                text = prefix + "the plans are the same."
        self.title.setText(text)
        self.show_reasons(said)
        self.show_answers()
        self.viewer.changes_button.setStyleSheet(f"color: {CHANGE};" if changes or said or self.answers else "")
        self.viewer.draw_rail()

    def show_answers(self):
        """List the notes this version answered, at their spot in this version when it can be found."""
        if self.viewer.current is None:
            return
        times = self.viewer.player.frame_times()
        answers = []
        for note in self.viewer.note_panel.every:
            if self.answered_in.get(note["id"]) != self.viewer.current["id"]:
                continue
            frame = self.viewer.note_panel.note_frame(note)
            seconds = times[frame] if frame is not None and 0 <= frame < len(times) else None
            answers.append(dict(seconds=seconds, text=note["text"], status=note["status"], reply=note["reply"]))
        self.answers = answers
        self._fill()

    def toggle(self):
        if self.isHidden():
            if not self.viewer.close_strips(self):
                return
            self.show()
            self.load_history()
        else:
            self.hide()
            self.viewer.setFocus()
        self.viewer.draw_rail()

    def show_history(self, entries: list[dict], versions: dict[str, int]):
        """Show the journal (`clipflow.live.journal.entries`) under `versions`: snapshot key to index."""
        self.entries, self.versions = entries, versions
        if not versions:
            self.version, self.changes, self.answers = None, [], []
            self.title.setText("No versions yet." if entries else "Nothing here yet: no versions and no agent actions.")
            self.show_reasons([])
        self._fill()

    def _row(self, text: str, color: str, action: tuple = (), tip: str = "", bold: bool = False):
        item = QListWidgetItem(text)
        item.setForeground(QColor(color))
        item.setToolTip(tip or text)
        item.setSizeHint(QSize(0, 22))  # A long line is cut with "..."; the tooltip shows all of it.
        if bold:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        self.list.addItem(item)
        self.rows.append(action)

    def _actions(self, key: Optional[str], entries: list[dict]):
        """Add the folded line of a group of actions, and the actions themselves when it is unfolded."""
        if not entries:
            return
        unfolded = key in self.unfolded
        color = RED if any(entry["phase"] not in ENDS for entry in entries) else AGENT
        latest = f"  \u00b7  last: {action_row(entries[-1])}" if key is None and not unfolded else ""
        arrow = "\u25be" if unfolded else "\u25b8"
        self._row(f"    {arrow} {summary(entries)}{latest}", color, ("fold", key),
                  "Click to show or hide what the agent did")
        for entry in entries if unfolded else ():
            version = self.versions.get(entry["version"])
            text = action_row(entry, version_label(version) if version is not None else "")
            action: tuple = ("open", version, entry["seconds"]) if version is not None else ()
            if entry["found"]:
                text += f"  \u00b7  {len(entry['found'])} found"
                action = ("results", entry["at"])
            self._row(f"        {text}", ENDS.get(entry["phase"], (RED, ""))[0], action, text)
            for place, row in enumerate(entry["found"] if entry["at"] in self.searches else (), 1):
                self._row(f"{' ' * 17}{place:>2}  {row['title']}" + ("  \u2190 used" if row["used"] else ""),
                          GREEN if row["used"] else TEXT, ("show", entry["tab"], row["title"], row["key"]),
                          "Click to see or hear it in the Library")

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.list.scrollToBottom)  # Open at the newest work.

    def _fill(self, stay: bool = False):
        """Rebuild the rows. The list follows its end, or the version just opened, unless told to `stay`."""
        bar = self.list.verticalScrollBar()
        position, heading_row = bar.value(), None
        at_end = position >= bar.maximum() - 2
        groups: dict[Optional[str], list[dict]] = {}
        published: dict[str, dict] = {}
        waiting: list[dict] = []
        for entry in self.entries:
            if entry["kind"] == "version" and entry["version"] in self.versions:
                published[entry["version"]] = entry
                groups[entry["version"]], waiting = waiting, []
            elif entry["kind"] == "call":
                waiting.append(entry)
        self.list.clear()
        self.rows = []
        for key, index in self.versions.items():
            made = published.get(key)
            heading = version_label(index)
            if made:
                heading += f"  \u00b7  {time.strftime('%d.%m %H:%M', time.localtime(made['at']))}"
                heading += f"  \u00b7  {made['note']}" if made["note"] else ""
            shown = index == self.version
            heading_row = self.list.count() if shown else heading_row
            self._row(heading, GREEN if shown else TEXT, ("open", index, None), bold=shown)
            if shown:
                self._version_rows()
            self._actions(key, groups.get(key, []))
        if not self.versions:
            self._version_rows()  # The history has not been read yet.
        if waiting:
            working = waiting[-1]["phase"] == "working"
            self._row("Now  \u00b7  the agent is working" if working else "Since the last version",
                      AMBER if working else TEXT, bold=True)
            self._actions(None, waiting)
        self.list.setVisible(bool(self.rows))
        opened, self.marked = self.version != self.marked, self.version
        self.list.doItemsLayout()  # Qt measures new rows later; until then the bar is short and would cut `position`.
        bar.setValue(position)
        if at_end and not stay:
            self.list.scrollToBottom()
        if opened and heading_row is not None:
            self.list.scrollToItem(self.list.item(heading_row))

    def _version_rows(self):
        """Add the answered notes and the changes of the version on screen."""
        for answer in self.answers:
            self._row("    " + answer_row(answer), STATUS_COLORS.get(answer["status"], TEXT), ("seek", answer.get("seconds")),
                      "The agent's reply to your note" if answer.get("seconds") is not None
                      else "The agent's reply to your note; the spot is not found in this version")
        for change in self.changes or ():
            self._row("    " + change_row(change), DIM if change["action"] == "removed" else TEXT, ("seek", change["start"]),
                      f"{change['start']:.2f}-{change['end']:.2f}s  {change['action']}")

    def _clicked(self, item: QListWidgetItem):
        verb, *values = self.rows[self.list.row(item)] or ("",)
        if verb == "seek" and values[0] is not None:
            if self.viewer.meta:
                self.viewer.player.go_to_time(values[0])
        elif verb == "open":
            self.opened.emit(*values)
        elif verb == "show":
            self.wanted.emit(*values)
        elif verb in ("fold", "results"):
            shown = self.unfolded if verb == "fold" else self.searches
            shown ^= {values[0]}
            row, before = self.list.row(item), len(self.rows)
            self._fill(stay=True)
            # The clicked line stays where it is, unless it is so low that nothing it opened can be seen.
            opened = len(self.rows) - before
            if opened > 0:
                self.list.scrollToItem(self.list.item(row + min(opened, 3)))
