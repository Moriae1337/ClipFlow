"""Background release checks and an explicit install step for packaged Live."""

import sys
import time
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from clipflow import __version__
from clipflow.live.edits.projects import agent_seen, working
from clipflow.live.window.ui.widgets import Background
from clipflow.setup.updates import RELEASES, Release, download, install_windows, latest, verify_package

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow


class Updates(QDialog):
    """Keep update work independent of the settings panel and playback queue."""

    progress = Signal(int)

    def __init__(self, window: "LiveWindow") -> None:
        super().__init__(window)
        self.owner = window
        self.setWindowTitle("ClipFlow updates")
        self.setMinimumWidth(390)
        self.jobs = Background()
        self.stop = Event()
        self.release: Release | None = None
        self.package: Path | None = None
        self.platform = sys.platform
        if self.platform == "linux" and Path(sys.executable).resolve().parent == Path("/opt/clipflow"):
            self.platform = "deb"
        self.settings = QSettings("ClipFlow", "Updates")
        self.status = QLabel("Check GitHub Releases for a newer version.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.auto = QCheckBox("Check for updates daily")
        self.auto.setChecked(bool(self.settings.value("automatic", True, type=bool)))
        self.auto.toggled.connect(self._automatic)
        self.fetch = QCheckBox("Download new versions in the background")
        self.fetch.setChecked(bool(self.settings.value("download", False, type=bool)))
        self.fetch.setEnabled(self.auto.isChecked())
        self.fetch.toggled.connect(lambda enabled: self.settings.setValue("download", enabled))
        self.notice = QPushButton("Update available")
        self.notice.clicked.connect(self.open)
        self.notice.hide()
        cast(QHBoxLayout, window.header.layout()).insertWidget(1, self.notice)
        self.bar = QProgressBar()
        self.bar.hide()
        self.progress.connect(self.bar.setValue)
        self.action = QPushButton("Check for updates")
        self.action.clicked.connect(self._act)
        self.notes = QPushButton("Release notes")
        self.notes.clicked.connect(self._notes)
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        for widget in (QLabel(f"ClipFlow {__version__}"), self.auto, self.fetch, self.status, self.bar,
                       self.action, self.notes):
            layout.addWidget(widget)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._scheduled)
        self.timer.start(3_600_000)
        QTimer.singleShot(5000, self, self._scheduled)

    def _automatic(self, enabled: bool) -> None:
        self.settings.setValue("automatic", enabled)
        self.fetch.setEnabled(enabled)

    def _scheduled(self) -> None:
        if self.stop.is_set() or not self.auto.isChecked() or self.jobs.handlers:
            return
        elapsed = time.time() - cast(float, self.settings.value("checked", 0.0, type=float))
        if not 0 <= elapsed < 86400:
            self._check()

    def _notes(self) -> None:
        suffix = f"/tag/v{self.release.version}" if self.release else "/latest"
        QDesktopServices.openUrl(QUrl(RELEASES + suffix))

    def _check(self) -> None:
        self.action.setEnabled(False)
        self.status.setText("Checking GitHub Releases…")
        self.jobs.call("update", lambda: latest(self.platform), self._checked, self._failed)

    def _checked(self, release: Release | None) -> None:
        self.action.setEnabled(True)
        if release != self.release:
            self.package = None
        self.release = release
        self.notice.setVisible(bool(release))
        if not release:
            self.settings.setValue("checked", time.time())
            self.action.setText("Check for updates")
            self.status.setText("ClipFlow is up to date.")
            return
        # Recheck pending updates after a restart so the notification isn't lost for a day.
        self.settings.remove("checked")
        self.timer.start(86_400_000)
        previous = str(self.settings.value("package", "", type=str))
        if previous and self.settings.value("digest") == release.sha256:
            path = Path(previous)
            if path.is_absolute() and path.name == release.name and path.is_file():
                self.action.setEnabled(False)
                self.status.setText("Verifying previous download…")
                self.jobs.call("update", lambda: verify_package(path, release, self.stop),
                               self._ready, self._install_failed)
                return
        self.status.setText(f"ClipFlow {release.version} is available ({release.size / 1e6:.1f} MB).")
        self.action.setText("Download update")
        if self.auto.isChecked() and self.fetch.isChecked():
            self._act()
            return
        if not self.isVisible():
            self.owner.show_message(f"ClipFlow {release.version} available · Settings → Updates")

    def _failed(self, message: str) -> None:
        self.action.setEnabled(True)
        self.bar.hide()
        self.status.setText(f"Update failed. {message}")

    def _act(self) -> None:
        release = self.release
        if not release:
            self._check()
        elif self.package is None:
            folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
            if not folder:
                self._failed("Downloads folder unavailable.")
                return
            self.status.setText("Downloading and verifying the installer…")
            self.bar.setValue(0)
            self.bar.show()
            self.action.setEnabled(False)
            self.jobs.call("update", lambda: download(release, Path(folder), self.stop, self.progress.emit),
                           self._ready, self._failed)
        elif self.platform != "win32":
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.package.parent))):
                self.status.setText(str(self.package))
        else:
            self._install(self.package, release)

    def _ready(self, package: Path) -> None:
        assert self.release is not None
        self.settings.setValue("package", str(package))
        self.settings.setValue("digest", self.release.sha256)
        self.package = package
        self.bar.hide()
        self.action.setEnabled(True)
        windows = self.platform == "win32"
        self.action.setText("Install and close Live" if windows else "Show downloaded package")
        self.status.setText("Installer verified. Save your work before installing." if windows else
                            f"Verified {package.name}. Close ClipFlow and install the downloaded package.")
        if not self.isVisible():
            self.owner.show_message("Update downloaded · Settings → Updates")

    def _install(self, package: Path, release: Release) -> None:
        answer = QMessageBox.question(
            self, "Install ClipFlow", "Finish any renders and close ClipFlow MCP servers first. "
            "Close Live and launch the installer now?", QMessageBox.StandardButton.Yes |
            QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if working(agent_seen(self.owner.session.folder)):
            self.status.setText("Recent agent activity detected. Wait until the project is idle and retry.")
            return
        self.action.setEnabled(False)
        self.status.setText("Verifying and starting the installer…")
        self.jobs.call("update", lambda: install_windows(package, release, self.stop),
                       lambda _: self.owner.close(), self._install_failed)

    def _install_failed(self, message: str) -> None:
        self.settings.remove("package")
        self.package = None
        self.action.setText("Download update")
        self._failed(message)

    def shutdown(self) -> None:
        """Cancel pending transfers before the player exits."""
        self.timer.stop()
        self.stop.set()
        self.jobs.close()
        self.close()
