"""Review notes on the version on screen: writing, listing, moving between them and answering."""

from typing import Optional

from clipflow.live.feedback import answered
from clipflow.live.window.panels.notes import version_label
from clipflow.live.window.widgets import TEXT


class Comments:
    """Keep the window's notes in step with the store and act on them.

    Attributes:
        rows: Notes of the version on screen, as the store returns them.
        stamp: Modification time of the store when it was last read.
        target: The version and the first and last frame of the note being written.
    """

    def __init__(self, window):
        self.window = window
        self.rows: list[dict] = []
        self.stamp: Optional[int] = None
        self.target: Optional[tuple[dict, int, int]] = None

    def store_stamp(self) -> Optional[int]:
        try:
            return (self.window.session.folder / ".feedback.sqlite3").stat().st_mtime_ns
        except OSError:
            return None

    def show_rows(self, notes: list, select: Optional[int] = None):
        self.rows = notes
        waiting = sum(1 for note in notes if note.get("status") != "resolved")
        self.window.notes.setText(f"notes {waiting}")
        self.window.notes.setStyleSheet(f"color: {TEXT if waiting else '#464D50'};")
        self.window.note_panel.current_revision = self.window.current and self.window.current["id"]
        versions = {item["id"]: index for index, item in enumerate(self.window.items)}
        self.window.note_panel.update_notes(notes, versions, select)
        self.window.changes.show_answers()
        self.window.draw_rail()

    def sync(self):
        """Reload notes when the store changes, for example after an agent reply."""
        if not self.window.meta or self.window.current is None:
            return
        stamp = self.store_stamp()
        if stamp == self.stamp:
            return
        self.stamp = stamp
        revision = self.window.current["id"]
        request = dict(action="notes", revision=revision)
        self.window.background.call("notes", lambda: self.window.session.execute(request),
                                    lambda result: self.show_rows(result["notes"]), self.window.show_message)
        folder, viewed = self.window.session.folder, self.window.session.viewed
        self.window.run_job("answered", lambda: answered(folder, viewed), self.window.changes.show_answered)

    def note_frame(self, note: dict) -> Optional[int]:
        if self.window.current and note["revision"] == self.window.current["id"]:
            return note["frame"]
        if note.get("suggestion"):
            return note["suggestion"]["frame"]
        return None

    def toggle_notes(self):
        for name, panel in self.window.panels.items():
            if not panel.isHidden():
                self.window.toggle_panel(name)
                if not self.window.note_panel.isHidden():
                    return
                break
        if not self.window.note_panel.isHidden() and not self.window.note_panel.writing:
            self.close_notes()
        else:
            self.show_notes()

    def show_notes(self):
        if not self.window.meta or self.window.note_panel.writing:
            return
        self.window.latest.setChecked(False)
        self.window.note_panel.current_revision = self.window.current["id"]
        self.window.close_strips(self.window.note_panel)
        self.window.note_panel.open_list()

    def write_note(self):
        if not self.window.meta or self.window.note_panel.writing:
            return
        self.window.latest.setChecked(False)
        self.window.player.step(0)
        first = last = self.window.player.frame
        if None not in self.window.player.range:
            first, last = self.window.player.range
        self.target = (self.window.current, first, last)
        self.window.versions.setEnabled(False)
        self.window.close_strips(self.window.note_panel)
        self.window.note_panel.open_editor(f"{version_label(self.window.versions.currentIndex())}  F{first}-{last}")

    def moment(self) -> str:
        """Where a note started now would go, such as "F12" or "F12-30"; empty without a video or inside a note."""
        if not self.window.meta or self.window.note_panel.writing:
            return ""
        first, last = self.window.player.range
        return f"F{self.window.player.frame}" if None in (first, last) else f"F{first}-{last}"

    def attach_item(self, title: str, request: str):
        """Attach a Library item to the note being written, or to a new one on this frame."""
        if not self.window.meta:
            self.window.show_message("Open a version first.")
            return
        self.window.toggle_panel("library")
        self.write_note()
        self.window.note_panel.attach(title, request)

    def close_notes(self):
        self.window.note_panel.close_panel()
        self.window.versions.setEnabled(True)
        self.window.setFocus()

    def save_comment(self, text: str):
        if not self.target:
            return
        if not text.strip():
            self.window.note_panel.body.setText("Enter a comment before saving.")
            return
        item, first, last = self.target
        if item is not self.window.current:
            self.window.note_panel.body.setText("Version changed. Recheck the spot.")
            return
        request = dict(action="add", revision=item["id"], frame=first, end=last, text=text.strip(),
                       sketch=self.window.sketch.result())

        def saved(result):
            self.close_notes()
            self.show_rows(result["notes"])
            here = self.window.session.agent_elsewhere() is None
            self.window.show_message("Saved. The agent reads it at its next review." if here else
                                     "Saved. The agent works in another edit; it reads this once it works here again.")

        self.window.background.call("add", lambda: self.window.session.execute(request), saved,
                                    self.window.note_panel.body.setText)

    def decide(self, note: dict):
        status = "pending" if note["status"] == "resolved" else "resolved"
        request = dict(action="decision", revision=self.window.current["id"], id=note["id"], version=note["version"],
                       status=status)
        self.window.background.call("decision", lambda: self.window.session.execute(request),
                                    lambda result: self.show_rows(result["notes"], note["id"]),
                                    self.window.show_message)

    def open_original(self, note: dict):
        index = self.window.version_index(note["revision"])
        if index is not None:
            self.window.player.media.pause()
            if self.window.comparison.followers:
                self.window.comparison.end()
            self.window.latest.setChecked(False)
            self.window.select(index, (note.get("sketch") or note)["seconds"])

    def compare_note(self, note: dict):
        """Put the version a note was written on beside the newest one, at the note's moment; again to go back."""
        window, last = self.window, len(self.window.items) - 1
        index = window.version_index(note["revision"])
        if index is None:
            window.show_message("The version of this note is gone.")
            return
        if index == last:
            return  # The panel says so and disables the button.
        if window.comparison.shows(window.items[index], window.items[last]):
            window.comparison.end()
            return
        window.player.media.pause()
        if window.comparison.followers:
            window.comparison.end()
        window.select(last, note["seconds"])
        window.comparison.beside(window.items[index])

    def move_note(self, direction: int):
        here = self.window.player.frame
        options = [(abs(at - here), at, note["id"]) for note in self.window.note_panel.notes
                   if (at := self.note_frame(note)) is not None and (at - here) * direction > 0]
        if not options:
            self.window.show_message("No more notes this way. N lists all.")
            return
        _, at, key = min(options)
        self.window.player.step(at - here)
        self.show_notes()
        self.window.note_panel.select_id(key)
