"""Verify the packaged Live update flow without changing the user's installation."""

import hashlib
import io
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtMultimedia")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from clipflow.live.window import updates
from clipflow.live.window.main import LiveWindow
from clipflow.setup import api_keys
from clipflow.setup import updates as releases


def _wait(app: QApplication, dialog: updates.Updates) -> None:
    deadline = time.monotonic() + 5
    while dialog.jobs.handlers:
        app.processEvents()
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_update_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(api_keys, "_keyring", lambda: None)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(updates, "QSettings", lambda *args: settings)
    monkeypatch.setattr(updates.QStandardPaths, "writableLocation", lambda location: str(tmp_path))
    package = b"verified setup"
    release = releases.Release("9.0.0", "ClipFlow-9.0.0-windows-x64-setup.exe", len(package),
                               hashlib.sha256(package).hexdigest())
    checks = []
    launches = []
    monkeypatch.setattr(updates, "latest", lambda platform: checks.append(platform) or release)
    monkeypatch.setattr(releases, "urlopen", lambda url, timeout: io.BytesIO(package))
    monkeypatch.setattr(updates, "install_windows", lambda path, release, stop: launches.append(path))
    window = LiveWindow(tmp_path, tmp_path / "tmp", base=tmp_path)
    try:
        assert window.updates is None
        window.updates = dialog = updates.Updates(window)
        dialog.platform = "win32"
        window.show()
        dialog.auto.setChecked(False)
        dialog._scheduled()
        assert not checks and not settings.value("automatic", type=bool)
        dialog.auto.setChecked(True)
        dialog.fetch.setChecked(True)
        dialog._scheduled()
        _wait(app, dialog)
        assert checks == ["win32"] and not launches
        assert dialog.package.read_bytes() == package
        assert dialog.notice.isVisible()
        saved = dialog.package
        dialog._scheduled()
        _wait(app, dialog)
        assert dialog.package == saved
        saved.write_bytes(b"replaced after download")
        dialog._scheduled()
        _wait(app, dialog)
        assert dialog.package is None and not launches
        dialog.action.click()
        _wait(app, dialog)
        assert dialog.package != saved and dialog.package.read_bytes() == package
        panel = window.panels["settings"]
        button = next(b for b in panel.findChildren(QPushButton) if b.text() == "Updates")
        button.click()
        assert dialog.isVisible()
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
        dialog.action.click()
        assert not launches
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
        monkeypatch.setattr(updates, "agent_seen", lambda folder: time.time())
        dialog.action.click()
        assert "activity" in dialog.status.text() and not launches
        monkeypatch.setattr(updates, "agent_seen", lambda folder: None)
        dialog.action.click()
        _wait(app, dialog)
        assert launches == [dialog.package]
        assert not window.isVisible()
    finally:
        if window.isVisible():
            window.close()
        app.processEvents()


def test_daily_and_manual_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(updates, "QSettings", lambda *args: settings)
    checks = []
    monkeypatch.setattr(updates, "latest", lambda platform: checks.append(platform))
    window = LiveWindow(tmp_path, tmp_path / "tmp", base=tmp_path)
    try:
        window.updates = dialog = updates.Updates(window)
        dialog._scheduled()
        _wait(app, dialog)
        assert "up to date" in dialog.status.text()
        dialog._scheduled()
        assert len(checks) == 1 and not dialog.jobs.handlers
        dialog.auto.setChecked(False)
        dialog.action.click()
        _wait(app, dialog)
        assert len(checks) == 2
    finally:
        window.close()
        app.processEvents()
