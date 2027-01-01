"""Open a video of the user as a new edit, and save a version where the user wants it."""

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QFileDialog, QMessageBox

from clipflow.live.edits.versions import file_name, save_copy
from clipflow.live.window.ui.widgets import version_label
from clipflow.setup import settings

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow


class VideoFiles:
    """Ask for files and copy them in the background.

    Attributes:
        save_folder: Where the last version was saved in this window.
    """

    def __init__(self, window: "LiveWindow") -> None:
        self.window = window
        self.open_folder = ""
        self.save_folder = ""

    def choose(self) -> None:
        """Ask for a video and open it."""
        if self.window.note_panel.writing:
            return
        path, _ = QFileDialog.getOpenFileName(self.window, "Open a video", self.open_folder,
                                              "Video (*.mp4 *.m4v *.mov *.mkv *.webm *.avi)")
        if path:
            self.open(path)

    def open(self, path: str, confirm: bool = True) -> None:
        """Start an edit from a video."""
        if self.window.note_panel.writing:
            return
        if self.window.items and confirm:
            answer = QMessageBox.question(
                self.window, "ClipFlow",
                "Open this video as a new V0? The agent continues from it. "
                "The current versions and notes stay in Projects.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.window.player.pause()
        self.window.latest.setChecked(True)
        self.window.status.setText("Preparing video...")
        request = dict(action="open", path=path, folder=self.window.session.folder)

        def opened(result):
            self.open_folder = str(Path(path).parent)
            if panel := self.window.panels.shown():
                self.window.panels.toggle(panel)
            self.window.show_message(f"Opened {result['opened']}")
            self.window.project.refresh()

        self.window.request(request, opened)

    def save(self) -> None:
        """Copy the version on screen, unchanged, to where the user wants it."""
        if self.window.current is None:
            self.window.show_message("No version to save yet.")
            return
        path = self.window.current["path"]
        version = version_label(self.window.version_index(self.window.current["id"]))
        name = file_name(f"{self.window.session.title()} {version}")
        if target := self.ask_target(name):
            self.window.background.call("save", lambda: save_copy(path, Path(target)),
                                        lambda saved: self.window.show_message(f"Saved {saved}"), self.window.show_message)

    def ask_target(self, name: str) -> str:
        """Ask where to save a video; an empty answer means the user cancelled."""
        preferred = settings.current("CLIPFLOW_EXPORT_DIR")
        folder = preferred if preferred and Path(preferred).is_dir() else self.save_folder
        folder = folder or QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MoviesLocation)
        dialog = QFileDialog(self.window, "Save video", folder, "MP4 video (*.mp4)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("mp4")  # Set here, so the overwrite question sees the final name.
        dialog.selectFile(name)
        if not dialog.exec():
            return ""
        self.save_folder = dialog.directory().absolutePath()
        return dialog.selectedFiles()[0]
