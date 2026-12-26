"""What changed in the version on screen, why, and which notes it answered."""

from typing import Optional

from PySide6.QtCore import QTimer

from clipflow.live import activity as live_activity
from clipflow.live.feedback import answered
from clipflow.live.reasons import reasons
from clipflow.live.version_changes import changes_between
from clipflow.live.window.panels.notes import CHANGE


class VersionChanges:
    """Fill the window's change panel for the version on screen.

    Attributes:
        answered_in: Note id -> the revision whose publish answered it.
        rows: Changes from the previous version, or `None` while they are being compared.
    """

    def __init__(self, window):
        self.window = window
        self.delay = QTimer(window)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self._compare)
        self.rows: Optional[list] = None
        self.answered_in: dict[str, str] = {}

    def show_answered(self, found: dict):
        self.answered_in = found
        self.show_answers()
        if self.window.change_panel.answers:
            self.window.changes_button.setStyleSheet(f"color: {CHANGE};")

    def load(self):
        """Compare the shown version's saved plan with the previous version's, off the UI thread."""
        if self.window.current is None:
            return
        index = next((i for i, item in enumerate(self.window.items) if item["id"] == self.window.current["id"]), -1)
        self.rows = None
        self.window.change_panel.comparing(index)
        if index > 0 and self.window.change_panel.isHidden():
            # Skip full video comparisons for versions the viewer just passes through.
            self.delay.start(350)
        else:
            self._compare()

    def _compare(self):
        if self.window.current is None:
            return
        paths = [item["path"] for item in self.window.items]
        path = self.window.current["path"]
        if path not in paths:
            return
        index = paths.index(path)
        folder, viewed = self.window.session.folder, self.window.session.viewed

        def work():
            said = reasons(folder, viewed).get(live_activity.revision_key(path), [])
            return index, changes_between(paths, index), said, answered(folder, viewed)

        self.window.run_job("changes", work, self._loaded)

    def load_history(self):
        if not self.window.change_panel.isHidden():
            session = self.window.session
            self.window.change_panel.follow(session.folder, session.viewed, self.window.version_keys(),
                                            self.window.run_job)

    def _loaded(self, result):
        index, found, said, self.answered_in = result
        rows = self.rows = found["changes"]
        panel = self.window.change_panel
        panel.show_changes(rows, index, index - 1 if index > 0 else None, found["method"])
        panel.show_reasons(said)
        self.show_answers()
        self.window.changes_button.setStyleSheet(f"color: {CHANGE};" if rows or said or panel.answers else "")
        self.window.draw_rail()

    def show_answers(self):
        """List the notes this version answered, at their spot in this version when it can be found."""
        if self.window.current is None:
            return
        times = self.window.player.frame_times()
        answers = []
        for note in self.window.comments.rows:
            if self.answered_in.get(note["id"]) != self.window.current["id"]:
                continue
            frame = self.window.comments.note_frame(note)
            seconds = times[frame] if frame is not None and 0 <= frame < len(times) else None
            answers.append(dict(seconds=seconds, text=note["text"], status=note["status"], reply=note["reply"]))
        self.window.change_panel.show_answers(answers)

    def toggle(self):
        if self.window.change_panel.isHidden():
            if not self.window.close_strips(self.window.change_panel):
                return
            self.window.change_panel.show()
            self.load_history()
        else:
            self.window.change_panel.hide()
            self.window.setFocus()
        self.window.draw_rail()

    def go_to(self, seconds: float):
        if self.window.meta:
            self.window.player.go_to_time(seconds)
