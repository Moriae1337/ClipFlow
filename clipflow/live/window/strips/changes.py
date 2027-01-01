"""Live activity and version changes in a single player panel."""

import time
from html import escape
from threading import Event
from typing import Any, Optional

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QShowEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from clipflow.live.review import descriptions, journal
from clipflow.live.review.feedback import answered
from clipflow.live.review.version_changes import picture_changes
from clipflow.live.window.ui.style import ACCENT, AGENT, AMBER, CHANGE, DIM, GREEN, RED, STATUS_COLORS, TEXT
from clipflow.live.window.ui.widgets import version_label

# How an agent action ended: colour and word. Successful ones need no word.
ENDS = dict(done=(DIM, ""), working=(AMBER, "working"), unfinished=(DIM, "no result"), cancelled=(DIM, "cancelled"))


def change_row(change: dict) -> str:
    """One list line: start time and what differs from there."""
    return f"{change['start']:6.2f}s   {change['text']}"


def answer_row(answer: dict) -> str:
    """One list line for a user note this version answers: when, the note, the status and the reply."""
    status = answer["status"].replace("_", " ")
    return f"{answer['seconds']:6.2f}s   \u21a9 your note  \u201c{answer['text']}\u201d  \u00b7 {status} \u2014 {answer['reply']}"


def took(ms: int) -> str:
    """A duration people read at a glance; under a second it says nothing."""
    seconds = round(ms / 1000)
    return "" if ms < 1000 else f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60:02d} s"


def action_row(entry: dict, version: str = "") -> str:
    """Format an agent operation in the project history."""
    at = time.strftime("%H:%M:%S", time.localtime(entry["at"]))
    status = ENDS.get(entry["phase"], (RED, entry["phase"]))[1]
    prefix = f"{at}   {entry['source']:<6}  {status or 'done':<9}   "
    parts = [entry["text"] + (f"  \u00d7{entry['count']}" if entry["count"] > 1 else "")]
    parts += [part for part in (f"\u2192 {version}" if version else "", took(entry["ms"]), entry["note"]) if part]
    return prefix + "  \u00b7  ".join(parts)


def summary(calls: list[dict]) -> str:
    """Count agent actions, their time and failures."""
    total = sum(entry["count"] for entry in calls)
    failed = sum(entry["count"] for entry in calls if entry["phase"] not in ENDS)
    parts = [f"{total} agent action{'s' if total != 1 else ''}" if total else "",
             took(sum(entry["ms"] for entry in calls)),
             f"{failed} not successful" if failed else ""]
    return "  \u00b7  ".join(part for part in parts if part)


class ChangePanel(QFrame):
    """Show recent work below the versions and fold earlier events under each published version."""

    opened = Signal(int, object)  # A version's index, and seconds on it or None.
    wanted = Signal(str, str, str)  # A search result's Library tab, title and id.

    def __init__(self, viewer: Any = None) -> None:
        super().__init__()
        self.viewer = viewer
        self._large_video = False
        self._stop = Event()
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self._compare)
        self.answered_in: dict[str, str] = {}
        self.setStyleSheet(f"ChangePanel {{ border-left: 2px solid {CHANGE}; }}"
                           f" QListWidget {{ background: palette(alternate-base); border: none; color: {TEXT}; }}"
                           f" QListWidget::item:selected {{ background: palette(highlight); color: white; }}")
        self.changes: Optional[list[dict]] = None
        self.answers: list[dict] = []
        self.version: Optional[int] = None  # The version on screen, which the changes and answers are of.
        self.entries: list[dict] = []
        self.versions: dict[str, int] = {}  # Snapshot key -> version index.
        self.unfolded: set[Optional[str]] = {None}  # Show work since the last version by default.
        self.searches: set[float] = set()  # Start times of the searches whose results show.
        self.read: Optional[tuple] = None  # The state of the journal and versions shown now.
        self.marked: Optional[int] = None  # The version the list was last scrolled for.
        self.rows: list[tuple] = []  # What a click on each list row does: a verb and its values.
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 4, 4)
        column.setSpacing(3)
        header = QHBoxLayout()
        heading = QLabel("Changes")
        heading.setStyleSheet(f"color: {ACCENT};")
        header.addWidget(heading)
        header.addSpacing(10)
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {DIM};")
        self.title.setWordWrap(True)
        header.addWidget(self.title, 1)
        self.status = QLabel()
        self.status.setStyleSheet(f"color: {AMBER};")
        header.addWidget(self.status)
        header.addSpacing(8)
        close = QPushButton("close")
        close.setToolTip("D or Esc")
        close.clicked.connect(self.toggle)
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

    def show_reason(self, why: Optional[str]) -> None:
        """Keep the agent's description separate from the computed changes."""
        self.reasons.setText(f"<b>agent &rsaquo; why</b>: {escape(why)}" if why else "")
        self.reasons.setVisible(bool(why))

    def show_answered(self, found: dict) -> None:
        """Keep which version answered each note and list the answers."""
        self.answered_in = found
        self.show_answers()
        if self.answers:
            self.viewer.changes_button.setStyleSheet(f"color: {CHANGE};")

    def load(self) -> None:
        """Compare the shown version with the previous one, off the UI thread."""
        if self.viewer.current is None:
            return
        index = self.viewer.version_index(self.viewer.current["id"])
        if index is None:
            return
        self.changes, self.answers, self.version = None, [], index
        self.title.setText(f"{version_label(index)}: comparing with the previous version...")
        self.show_reason(None)
        if not self.isHidden():
            self._fill()
        self._large_video = False
        if index > 0 and self.isHidden():
            # Skip full video comparisons for versions the viewer just passes through.
            width, height = (self.viewer.meta or {}).get("size", (0, 0))
            self._large_video = width * height >= 3840 * 2160
            self.delay.start(5000 if self._large_video else 350)
        else:
            self._compare()

    def cancel_comparison(self) -> None:
        """Stop decoding obsolete frames, including comparisons already running."""
        self.delay.stop()
        self._stop.set()

    def defer_comparison(self) -> None:
        """Give playback priority until the viewer requests the Changes panel."""
        if self._large_video and self.isHidden() and self.changes is None:
            self.cancel_comparison()
            self.viewer._comparisons.cancel("changes")
            self.delay.start(5000)

    def _compare(self) -> None:
        if self.viewer.current is None:
            return
        if self.isHidden() and self._large_video and self.viewer.player.playing():
            self.delay.start()
            return
        paths = [item["path"] for item in self.viewer.items]
        path = self.viewer.current["path"]
        if path not in paths:
            return
        index = paths.index(path)
        folder, viewed = self.viewer.session.folder, self.viewer.session.viewed

        self._stop.set()
        self._stop = stop = Event()

        def work():
            said = descriptions.read(path)
            changes = picture_changes(paths[index - 1], path, stop.is_set) if index else None
            return index, changes, said, answered(folder, viewed)

        self.viewer.run_job("changes", work, self._loaded)

    def load_history(self) -> None:
        """Read the agent's activity again when it changed."""
        if self.isHidden():
            return
        folder, session = self.viewer.session.folder, self.viewer.session.viewed
        versions = self.viewer.version_keys()
        read = (journal.stamp(folder), session, tuple(versions))
        if read != self.read:
            self.read = read
            self.viewer.run_job("history", lambda: journal.entries(folder, session),
                                lambda found: self.show_history(found, versions))

    def _loaded(self, result: dict) -> None:
        index, changes, said, self.answered_in = result
        self.changes = changes
        self.version = index
        title = version_label(index)
        if index == 0:
            text = f"{title}  \u00b7  first version"
        else:
            prefix = f"{title} vs {version_label(index - 1)}: "
            if changes is None:
                text = prefix + "could not compare these versions."
            else:
                places = f"{len(changes)} place{'s' if len(changes) != 1 else ''} where the picture differs"
                text = prefix + (places if changes else "the pictures look the same") + ". Sound is not compared."
        self.title.setText(text)
        self.show_reason(said)
        self.show_answers()
        self.viewer.changes_button.setStyleSheet(f"color: {CHANGE};" if changes or said or self.answers else "")
        self.viewer.draw_rail()

    def show_answers(self) -> None:
        """List the notes this version answered, at the time they were written on."""
        if self.viewer.current is None:
            return
        self.answers = [note for note in self.viewer.note_panel.every
                        if self.answered_in.get(note["id"]) == self.viewer.current["id"]]
        if not self.isHidden():
            self._fill()

    def toggle(self) -> None:
        """Open or close the list."""
        if self.isHidden():
            if not self.viewer.close_strips(self):
                return
            self.show()
            if self.delay.isActive():
                self.delay.stop()
                self._compare()
            self._fill()
            self.load_history()
        else:
            self.hide()
            self.viewer.setFocus()
        self.viewer.draw_rail()

    def show_history(self, entries: list[dict], versions: dict[str, int]) -> None:
        """Show the journal (`clipflow.live.review.journal.entries`) under `versions`: snapshot key to index."""
        self.entries, self.versions = entries, versions
        if not versions:
            self.version, self.changes, self.answers = None, [], []
            self.title.setText("" if entries else "Waiting for changes")
            self.show_reason(None)
        self._fill()

    def _row(self, text: str, color: str, action: tuple = (), tip: str = "", bold: bool = False) -> None:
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

    def _actions(self, key: Optional[str], entries: list[dict]) -> None:
        """Show recent events directly and group earlier ones by version."""
        if not entries:
            return
        if not self.versions:
            for entry in entries:
                self._action(entry)
            return
        unfolded = key in self.unfolded
        color = RED if any(entry["phase"] not in ENDS for entry in entries) else DIM
        arrow = "\u25be" if unfolded else "\u25b8"
        label = summary(entries)
        if key is None:
            latest = version_label(max(self.versions.values()))
            text = f"{arrow} Since {latest}  \u00b7  {label}"
        else:
            text = f"    {arrow} {label}"
        self._row(text, color, ("fold", key), "Show or hide agent actions")
        for entry in entries if unfolded else ():
            self._action(entry)

    def _action(self, entry: dict) -> None:
        version = self.versions.get(entry["version"])
        text = action_row(entry, version_label(version) if version is not None else "")
        action: tuple = ("open", version, entry["seconds"]) if version is not None else ()
        if entry["found"]:
            text += f"  \u00b7  {len(entry['found'])} found"
            action = ("results", entry["at"])
        color = TEXT if entry["phase"] == "done" else ENDS.get(entry["phase"], (RED, ""))[0]
        self._row(text, color, action, text)
        for place, row in enumerate(entry["found"] if entry["at"] in self.searches else (), 1):
            self._row(f"{' ' * 17}{place:>2}  {row['title']}", TEXT, ("show", entry["tab"], row["title"], row["key"]),
                      "Click to see or hear it in the Library")

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.list.scrollToBottom)  # Open at the newest work.

    def _fill(self, stay: bool = False) -> None:
        """Rebuild the rows. The list follows its end, or the version just opened, unless told to `stay`."""
        bar = self.list.verticalScrollBar()
        position = bar.value()
        at_end = position >= bar.maximum() - 2
        self.list.clear()
        self.rows = []
        heading_row = self._change_rows()
        self.list.setVisible(bool(self.rows))
        self.list.doItemsLayout()  # Qt measures new rows later; until then the bar is short and would cut `position`.
        bar.setValue(position)
        if at_end and not stay:
            self.list.scrollToBottom()
        if heading_row is not None:
            self.list.scrollToItem(self.list.item(heading_row))

    def _change_rows(self) -> Optional[int]:
        heading_row = None
        groups: dict[Optional[str], list[dict]] = {}
        published: dict[str, dict] = {}
        waiting: list[dict] = []
        running: list[dict] = []
        for entry in self.entries:
            if entry["kind"] == "version" and entry["version"] in self.versions:
                published[entry["version"]] = entry
                groups[entry["version"]], waiting = waiting, []
            elif entry["kind"] == "call" and entry["phase"] == "working":
                running.append(entry)
            elif entry["kind"] == "call":
                waiting.append(entry)
        count = sum(entry["count"] for entry in running)
        self.status.setText(f"{count} running" if count else "")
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
        self._actions(None, waiting)
        for entry in running:
            self._action(entry)
        opened, self.marked = self.version != self.marked, self.version
        return heading_row if opened else None

    def _version_rows(self) -> None:
        """Add the answered notes and the changes of the version on screen."""
        for answer in self.answers:
            self._row("    " + answer_row(answer), STATUS_COLORS.get(answer["status"], TEXT), ("seek", answer["seconds"]),
                      "The agent's reply to your note. Click for the time you wrote it at.")
        for change in self.changes or ():
            self._row("    " + change_row(change), DIM if change["action"] == "removed" else TEXT, ("seek", change["start"]),
                      f"{change['start']:.2f}-{change['end']:.2f}s  {change['action']}")

    def _clicked(self, item: QListWidgetItem) -> None:
        verb, *values = self.rows[self.list.row(item)] or ("",)
        if verb == "seek":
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
