"""The project on screen: watch its folder, switch to another one and delete it."""

from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from PySide6.QtCore import QFileSystemWatcher, QTimer

from clipflow.live import presence
from clipflow.live.edits.versions import session_files
from clipflow.live.window.ui.widgets import Background

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow

SCAN_TICKS = 7  # The timer scans the folder this seldom while the file watcher works.


class OpenProject:
    """Follow the live folder of the session and tell the window about its versions.

    Attributes:
        viewing: Holds the folder open to agent reports until closed.
    """

    def __init__(self, window: "LiveWindow", poll_ms: int) -> None:
        self.window, self.session = window, window.session
        self.viewing = ExitStack()
        self.scans = Background()  # Settings and directory scans can both wait on external resources.
        self.scanning = False
        self._rescan = False
        self._ticks = 0
        self._epoch = 0  # Grows with every switch or refresh, so that older scans are dropped.
        self._deleting = False
        self.watcher = QFileSystemWatcher(window)
        self.watcher.directoryChanged.connect(lambda _: self.poll())
        self.timer = QTimer(window)
        self.timer.timeout.connect(self.tick)
        self.timer.start(poll_ms)
        self._register()

    # Versions

    def tick(self) -> None:
        """Follow notes every tick and back up a working file watcher every seven ticks."""
        if self._deleting:
            return
        self._ticks += 1
        if self._ticks >= SCAN_TICKS or str(self.session.folder) not in self.watcher.directories():
            self.poll()
        else:
            self.window.sync_activity()

    def poll(self) -> None:
        """Coalesce watcher bursts while a directory scan runs off the UI thread."""
        if self._deleting:
            return
        if self.scanning:
            self._rescan = True
            return
        self._ticks = 0
        self._watch_folder()
        folder, viewed = self.session.folder, self.session.viewed
        epoch = self._epoch
        self.scanning = True

        def finish(files):
            self.scanning = False
            if (epoch, folder, viewed) == (self._epoch, self.session.folder, self.session.viewed):
                if isinstance(files, str):
                    self.window.show_message(files)
                else:
                    self.window.show_versions(files)
            if self._rescan:
                self._rescan = False
                self.poll()

        read = self.read_versions
        self.scans.call("versions", lambda: read(folder, viewed), finish, finish)

    def refresh(self) -> None:
        """Apply an explicit refresh immediately and discard earlier poll results."""
        self._epoch += 1
        self._watch_folder()
        self.window.show_versions(self.read_versions(self.session.folder, self.session.viewed))

    @staticmethod
    def read_versions(folder: Path, viewed: Optional[str]) -> dict[str, Path]:
        """Return the published files by version id, or nothing while the folder cannot be read."""
        try:
            return session_files(folder, viewed) if folder.is_dir() else {}
        except (OSError, ValueError):
            return {}

    def _watch_folder(self) -> None:
        folder = self.session.folder
        if str(folder) not in self.watcher.directories() and folder.is_dir():
            self.watcher.addPath(str(folder))

    # Switching

    def show(self, result: dict) -> None:
        """Another project is now watched: start over with its versions."""
        self._register()
        self.window.panels.mark_open()
        self._unload()
        self.refresh()
        after: dict = {True: " New versions go here.", False: " The agent goes on in its own edit."}
        self.window.show_message(f"Opened {result.get('name', 'project')}." + after.get(result.get("destination"), ""))
        self.window.setFocus()

    def follow_agent(self) -> None:
        """Open the edit the agent works in."""
        self.window.request(dict(action="follow_agent"), self.show, channel="switch")

    def continue_here(self) -> None:
        """Send new versions to the edit on screen."""
        self.window.request(dict(action="continue_here"), self.show, channel="switch")

    def delete(self, request: dict, finished: Callable) -> None:
        """Release open files before moving them and reopen the edit if deletion fails."""
        window = self.window
        if not window.close_strips():
            finished("Save or cancel the note first.")
            return
        self._deleting = True
        self._unload()
        self.viewing.close()
        readers = (*window.readers, self.scans, window.panels["projects"].early)

        def remove():
            # Windows cannot move a video while a worker still has it open.
            for reader in readers:
                if not reader.pool.waitForDone(5000):
                    raise ValueError("Project files are still in use. Try again shortly.")
            return self.session.execute(request)

        def done(result):
            self._deleting = False
            self._register()
            self.refresh()
            finished(result)

        window.background.call("delete_project", remove, done, done)

    def stop(self) -> None:
        """Stop watching. `viewing` stays open until the window has finished its work."""
        self.timer.stop()
        self.watcher.blockSignals(True)
        self._epoch += 1
        self._rescan = False
        self.scans.close()

    def _register(self) -> None:
        """Keep the workspace open to agent reports."""
        self.viewing.close()
        # The workspace's own folder too: looking at another project must not stop the agent's versions there.
        for watched in {self.session.folder.resolve(), self.session.base.resolve() / "output/live"}:
            try:
                self.viewing.enter_context(presence.listener(watched))
            except OSError:
                pass  # Without it the agent's progress just does not appear live.

    def _unload(self) -> None:
        self._epoch += 1
        for path in self.watcher.directories():
            self.watcher.removePath(path)
        self.window.unload()
