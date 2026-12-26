"""Model downloads started from the settings panel: starting them and following their status files."""

import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QTimer


def percent(download: dict) -> str:
    total = download.get("total") or 0
    return f"{min(99, int(100 * (download.get('done') or 0) / total))}%" if total else "..."


def size(download: dict) -> str:
    return f"{(download.get('done') or 0) / 1e6:.0f} of {download['total'] / 1e6:.0f} MB"


class ModelDownloads(QObject):
    """Run model downloads as separate processes and report their progress in the panel.

    Attributes:
        running: Profile name -> its last read status.
    """

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.running: dict[str, dict] = {}
        self.watch = QTimer(self)
        self.watch.timeout.connect(self.check)
        self.watch.start(1000)

    def start(self, profile: str):
        """Start a model download in its own process; it keeps going if this panel or the player closes."""
        from clipflow.setup import downloads as download_status

        if (download_status.read(profile) or {}).get("state") == "running":
            self.panel.detail.message.setText("This model is already downloading.")
            return
        python = Path(sys.executable)
        if getattr(sys, "frozen", False):
            cli = python.with_name("clipflow.exe" if sys.platform == "win32" else "clipflow")
            started, _ = QProcess.startDetached(str(cli if cli.is_file() else python), ["download-model", profile])
        else:
            quiet = python.with_name("pythonw.exe")  # No console window on Windows.
            program = quiet if sys.platform == "win32" and quiet.is_file() else python
            started, _ = QProcess.startDetached(str(program), ["-m", "clipflow.setup.models", profile])
        if not started:
            self.panel.detail.message.setText("Could not start the download.")
            return
        self.running[profile] = dict(profile=profile, state="running", done=0, total=0, since=time.time())
        self.panel.detail.message.setText(
            "Downloading. You can close this panel or the player; the download keeps going.")
        self.panel.cards.fill()

    def check(self):
        """Read the download status files: show progress, and report and forget finished downloads."""
        from clipflow.setup import downloads as download_status

        found = download_status.read_all()
        before = {name: percent(data) for name, data in self.running.items()}
        running = {name: data for name, data in found.items() if data.get("state") == "running"}
        # A just-started download may not have written its file yet.
        news = []
        for name, data in self.running.items():
            if name in found or data.get("total"):
                continue
            if time.time() - data.get("since", 0) < download_status.STALE_SECONDS:
                running.setdefault(name, data)
            else:
                news.append(f"{self.panel.feature_label(name)} download did not start.")
        for name, data in found.items():
            state = data.get("state")
            if state == "running":
                continue
            title = self.panel.feature_label(name)
            if state == "done":
                news.append(f"{title} downloaded.")
            elif state == "failed":
                news.append(f"{title} download failed: {data.get('reason') or 'unknown'}.")
            else:
                news.append(f"{title} download stopped. Press Download to try again.")
            download_status.clear(name)
        self.running = running
        visible = not self.panel.isHidden()
        if news:
            text = " ".join(news)
            if visible:
                self.panel.detail.message.setText(text)
                self.panel.ask(dict(action="settings"), lambda result: self.panel.loaded(result, text))
            else:
                self.panel.notify(text)
        elif running and not visible:
            self.panel.notify(" ".join(f"Downloading {self.panel.feature_label(name)} {percent(data)}"
                                       for name, data in running.items()))
        if visible and not news and before != {name: percent(data) for name, data in running.items()}:
            self.panel.cards.fill()
