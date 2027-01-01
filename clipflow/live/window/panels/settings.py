"""The settings panel: what works, what to set up next, and the raw values behind them on request."""

import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, cast

from PySide6.QtCore import QProcess, QSignalBlocker, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from clipflow.core.files import direct
from clipflow.core.paths import cache_root, library_root, model_directory, workspace_id
from clipflow.live.edits import projects
from clipflow.live.session import ReviewSession
from clipflow.live.window.panels.appearance import AppearanceEditor
from clipflow.live.window.panels.settings_detail import HEALTH, STATES, SettingDetail, key_line
from clipflow.live.window.ui.style import ACCENT_FILL, AMBER, CARD, DIM, GREEN, RED, SOFT, TEXT
from clipflow.live.window.ui.widgets import Background, Panel, amount, card, label, selectable
from clipflow.setup import api_keys, downloads, settings

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow

SECTIONS = tuple((name.lower(), name) for name in
                 ("General", "Editing", "Agent", "Models", "Services", "Appearance"))


# The short line a card shows; the full note is in the detail.
STATE_LINE = dict(download="model not downloaded", install="needs a Python package",
                  attention="not found where it should be")


def card_id(item: Optional[QListWidgetItem]) -> Optional[str]:
    """Identify a card across refreshes."""
    data = item.data(Qt.ItemDataRole.UserRole) if item else None
    return (data.get("id") or data.get("key")) if data else None


def percent(download: dict) -> str:
    """Write download progress as a percentage."""
    total = download.get("total") or 0
    return f"{min(99, int(100 * (download.get('done') or 0) / total))}%" if total else "..."


def downloaded(download: dict) -> str:
    """Write how much of a download has arrived."""
    return f"{(download.get('done') or 0) / 1e6:.0f} of {download['total'] / 1e6:.0f} MB"


def open_text(path: str) -> bool:
    """Open a text file for editing and tell whether a program started."""
    if sys.platform == "win32":  # Windows often has no program for .md files.
        return QProcess.startDetached("notepad.exe", [str(Path(path))])[0]
    return QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class SettingsPanel(Panel):
    """Browse settings and review changes in a detail pane."""

    def __init__(self, parent: QWidget, session: "ReviewSession", background: Background, notify: Callable[[str], None],
                 formatted: Callable[[dict], None]) -> None:
        super().__init__("Settings", parent)
        self.session, self.background = session, background
        self.result: dict = {}
        self.section = SECTIONS[0][0]
        self.detail = SettingDetail(self)
        self.running: dict[str, dict] = {}
        self.download_timer = QTimer(self)
        self.download_timer.timeout.connect(self.check_downloads)
        self.download_timer.start(1000)
        self.summary = label("", RED)  # Only what is broken; each card shows its own state.
        self.header.addSpacing(16)
        self.header.addWidget(self.summary)
        self.header.addStretch(1)
        self.space = label("", SOFT)
        self.header.addWidget(self.space)
        self.list = selectable(QListWidget())
        self.list.currentItemChanged.connect(self._selection_changed)
        self.appearance: Optional[AppearanceEditor] = None
        self.body = body = QHBoxLayout()
        body.addWidget(self._build_sections())
        body.addSpacing(10)
        body.addWidget(self.list, 1)
        body.addSpacing(14)
        body.addWidget(self.detail, 1)
        self.layout_.addLayout(body, 1)
        self.nav.setCurrentRow(0)
        self.notify, self.formatted = notify, formatted
        self.early = Background()  # Its own thread: other panels do not wait for it.

    def fill_cards(self, chosen: Optional[str] = None) -> None:
        """List the cards of the open section and select `chosen`, or the card selected before."""
        if self.section == "appearance":
            return
        with QSignalBlocker(self.list):
            self._populate(chosen or self.selected_id())
        self.detail.show_item()

    def _populate(self, chosen: Optional[str]) -> None:
        self.list.clear()
        if not self.result:
            return
        rows = self.rows()
        section = self.section
        features = self.result.get("features") or []
        if section in ("models", "services"):
            if "features" not in self.result:
                return
            groups = {"local": ""} if section == "models" else {"tool": "Local tools", "online": "Stock media"}
            for group, title in groups.items():
                if title:
                    self._group(title)
                for feature in features:
                    if feature["group"] == group:
                        self._feature_card(feature)
        if section == "services":
            keys = self.result.get("keys") or []
            stock = {"PIXABAY_API_KEY", "FREESOUND_API_KEY"}
            for row in keys:
                if row["key"] in stock:
                    self._key_card(row)
            self._group("Voice generation")
            for row in keys:
                if row["key"] not in stock:
                    self._key_card(row)
        elif section == "agent":
            self._memory_card()
        for key in settings.SECTIONS.get(section, ()):
            self._row_card(rows[key])
        if section == "agent":
            self._agent_cards()
        ids = [card_id(self.list.item(i)) for i in range(self.list.count())]
        target = ids.index(chosen) if chosen and chosen in ids else next((i for i, key in enumerate(ids) if key), 0)
        if self.list.count():
            self.list.setCurrentRow(target)

    def _group(self, title: str) -> None:
        item = QListWidgetItem(title)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        item.setSizeHint(QSize(0, 28))
        self.list.addItem(item)

    def _card(self, data: dict, title: str, line: str, color: str, word: str,
              action: Optional[str] = None) -> None:
        frame, layout = card(CARD)
        dot = QLabel("\u25cf")
        dot.setStyleSheet(f"color: {color}; font-size: 11px;")
        layout.addWidget(dot)
        column = QVBoxLayout()
        column.setSpacing(1)
        column.addWidget(label(title, TEXT))
        sub = label(line, DIM, 11)
        sub.setToolTip(line)
        column.addWidget(sub)
        layout.addLayout(column, 1)
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, data)
        item.setSizeHint(QSize(0, 50))
        if action:
            press = QPushButton(action)
            press.setStyleSheet(f"color: {color};")
            press.setCursor(Qt.CursorShape.PointingHandCursor)
            press.clicked.connect(lambda: self.act_on(item))
            layout.addWidget(press)
        else:
            layout.addWidget(label(word, color, 12))
        self.list.addItem(item)
        self.list.setItemWidget(item, frame)

    def _key_card(self, row: dict) -> None:
        saved = row["environment"] or row["where"]
        color = GREEN if saved else DIM
        line = f"{row['use']} \u00b7 {key_line(row)}"
        self._card(dict(row, kind="api_key", id=row["key"]), row["label"], line, color,
                   "saved" if saved else "add key")

    def _feature_card(self, feature: dict) -> None:
        color, word, action = STATES[feature["state"]]
        line = STATE_LINE.get(feature["state"], feature["line"])
        download = self.running.get(feature.get("profile") or "")
        if download:
            color, word, action = AMBER, percent(download), None
            line = "downloading" + (f", {downloaded(download)}" if download.get("total") else "...")
        self._card(dict(feature, kind="feature"), feature["label"], line, color, word, action)

    def _row_card(self, row: dict) -> None:
        color, word = HEALTH[row["health"]]
        line = row.get("used") or row.get("note") or ""
        if row["kind"] == "choice":
            color, word = (GREEN, "your choice") if row["chosen"] else (DIM, "default")
        self._card(row, row["label"], line, color, word)

    def _memory_card(self) -> None:
        """Show how many rules are saved and whether the agent gets them."""
        row, memory = self.rows()["CLIPFLOW_MEMORY"], self.result["memory"]
        on = bool(memory["file"]) and row["state"] == "ready"
        count = memory["error"] or f"{len(memory['rules'])} of {memory['limit']} rules"
        line = "needs the Global folder" if not memory["file"] else count if on else f"off \u00b7 {count}"
        color = RED if memory["error"] else DIM if not on else AMBER if memory["warning"] else GREEN
        self._card(dict(row, kind="memory", on=on, memory=memory), row["label"], line, color, "off",
                   "Open" if memory["file"] else None)

    def _agent_card(self, key: str, title: str, purpose: str) -> None:
        connected = self.result["agents"][key]
        health, word = ("ready", "configured") if connected else ("optional", "not configured")
        note = "" if connected else f"Add clipflow-mcp to {title}. The README has the command."
        self._card(dict(key=f"system:{key}", label=title, kind="system", health=health, note=note, purpose=purpose,
                        status_text=word),
                   title, "ClipFlow setup found" if connected else "Setup required", HEALTH[health][0], word)

    def _agent_cards(self) -> None:
        self._agent_card("codex", "Codex", "Codex edits your video and reads your notes from here.")
        self._agent_card("claude", "Claude Code",
                         "Claude edits your video, reads your notes and measures sound. Listen to the final mix.")
        self._agent_card("gemini", "Gemini", "Use Antigravity or Gemini CLI to edit your video and read your notes.")

    def _selection_changed(self, current: Optional[QListWidgetItem],
                           previous: Optional[QListWidgetItem]) -> None:
        if previous and current and card_id(current) != card_id(previous):
            self.detail.message.clear()
        self.detail.show_item()

    def _build_sections(self) -> QListWidget:
        """Make the list of sections on the left."""
        self.nav = QListWidget()
        self.nav.setFixedWidth(150)
        self.nav.setStyleSheet(f"QListWidget {{ background: transparent; border: none; }}"
                               f" QListWidget::item {{ padding-left: 8px; color: {SOFT}; }}"
                               f" QListWidget::item:selected {{ background: {CARD}; color: {TEXT};"
                               f" border-left: 2px solid {ACCENT_FILL}; }}")
        for key, title in SECTIONS:
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setSizeHint(QSize(0, 34))
            self.nav.addItem(item)
        self.nav.currentItemChanged.connect(lambda item, _: self.show_section(
            item.data(Qt.ItemDataRole.UserRole)) if item else None)
        return self.nav

    # Loading

    def ask(self, request: dict, then: Callable[[dict], None], failed: Optional[Callable[[str],
            None]] = None) -> None:
        """Send one request off the UI thread; an error is shown under the editor unless `failed` takes it."""
        self.background.call("settings", lambda: self.session.execute(request), then,
                             failed or self.detail.message.setText)

    def prepare(self) -> None:
        """Read the settings once in the background; opening the panel then shows them at once."""
        if not self.result:
            self.early.call("settings", lambda: self.session.execute(dict(action="settings", defer_checks=True)),
                            self.loaded, self.show_failure)

    def stop(self) -> None:
        """Stop reading before the window closes. Downloads keep going."""
        self.download_timer.stop()
        self.early.close()

    def open(self) -> None:
        """Show the panel and read the settings again."""
        super().open()
        if not self.result:  # Opened before `prepare` finished; the empty editor would show meanwhile.
            self.detail.hide()
            self.summary.setText("reading...")
            if "settings" not in self.early.handlers:
                self.prepare()
        elif "checks" not in self.early.handlers:
            self.ask(dict(action="settings"), self.loaded, self.show_failure)
        (self.nav if self.section == "appearance" else self.list).setFocus()

    def show_failure(self, error: str) -> None:
        """Say why the settings could not be read."""
        self.detail.setVisible(self.section != "appearance")
        self.summary.clear()
        self.detail.message.setText(error)

    def loaded(self, result: dict, message: str = "") -> None:
        """Show the settings that were read, then ask for the slower checks."""
        chosen = self.selected_id()
        self.result = result
        self.detail.setVisible(self.section != "appearance")
        if result.get("saved_key"):
            self.detail.message.setText("Saved. The agent checks saved keys on its next online request.")
        elif result.get("removed_key"):
            self.detail.message.setText("Removed.")
        else:
            self.detail.message.setText(message)
        self.early.cancel("checks")
        if "features" in result:
            self._summary()
        else:
            self.summary.setText("Checking tools and services...")
            request = dict(action="settings_checks", settings=result["settings"])
            self.early.call("checks", lambda: self.session.execute(request),
                            lambda checks: self._checked(result, checks), self.show_failure)
        self.fill_cards(chosen)
        self.refresh_space()

    def _checked(self, result: dict, checks: dict) -> None:
        if self.result is not result:
            return
        result.update(checks)
        self._summary()
        # Keep unsaved edits in the other sections intact.
        if self.section in ("models", "services"):
            self.fill_cards()
            self.refresh_space()

    def _summary(self) -> None:
        broken = sum(feature["state"] == "attention" for feature in self.result["features"])
        self.summary.setText(f"{broken} to fix" if broken else "")

    def rows(self) -> dict[str, dict]:
        """Return the settings by key."""
        return {row["key"]: row for row in self.result.get("settings") or []}

    def setting_label(self, key: str) -> str:
        """Return the name of a setting."""
        row = self.rows().get(key)
        return row["label"] if row else key

    def feature_label(self, profile: str) -> str:
        """Return the name of a feature."""
        for feature in (self.result or {}).get("features") or []:
            if profile in (feature.get("profile"), feature.get("model"), feature["id"]):
                return feature["label"]
        return profile

    # Sections

    def show_section(self, key: str) -> None:
        """List the cards of one section."""
        self.section = key
        if self.result:
            self.detail.message.clear()
        self.space.clear()
        appearance = key == "appearance"
        if appearance and self.appearance is None:
            self.appearance = AppearanceEditor(cast("LiveWindow", self.window()))
            self.body.addWidget(self.appearance, 1)
        if self.appearance is not None:
            self.appearance.setVisible(appearance)
        self.list.setVisible(not appearance)
        self.detail.setVisible(not appearance and (bool(self.result) or not self.summary.text()))
        self.fill_cards()
        self.refresh_space()

    def refresh_space(self) -> None:
        """Show how much disk space ClipFlow uses."""
        if not self.result:
            return
        if self.section == "models" and "features" in self.result:
            self.space.setText(model_summary(self.result["features"]))
        elif self.section == "general":
            base = self.session.base

            def ready(text):
                if self.section == "general":
                    self.space.setText(text)

            self.early.call("space", lambda: storage_summary(base), ready, lambda _: ready("Storage unavailable"))

    def test_connection(self) -> None:
        """Check the key of the chosen service."""
        key = self.selected_id()
        item = self.item()
        assert item is not None
        name = item["label"]
        if key != "openverse" and self.detail.secret.text():
            self.detail.message.setText("Save the new key before testing.")
            return

        def report(message):
            if self.selected_id() == key:
                self.detail.message.setText(f"{name} - {message}")
            self.detail.test.setEnabled(True)

        self.detail.test.setEnabled(False)
        self.detail.message.setText(f"Checking {name}...")
        self.early.call("connection", lambda: api_keys.check(str(key)), report,
                        lambda _: report("Could not verify access."))

    # The selected card

    def selected_id(self) -> Optional[str]:
        """Return the id of the chosen card, or None."""
        return card_id(self.list.currentItem())

    def item(self) -> Optional[dict]:
        """Return the chosen card, or None."""
        current = self.list.currentItem()
        return current.data(Qt.ItemDataRole.UserRole) if current else None

    def open_memory(self) -> None:
        """Open the rules in a text editor."""
        def show(result):
            opened = open_text(result["path"])
            self.detail.message.setText("Save the file to change the rules. The agent reads them in its next session."
                                        if opened else f"Open it yourself: {result['path']}")
        self.ask(dict(action="memory_file"), show)

    def toggle_memory(self) -> None:
        """Switch Agent Memory on or off."""
        data = self.item()
        if not data or data["kind"] != "memory":
            return
        request = dict(action="setting", key=data["key"], value="0" if data["on"] else "")
        text = f"Agent Memory is {'off' if data['on'] else 'on'}."
        self.ask(request, lambda result: self.loaded(dict(result, saved=None), text))

    def remove_model(self) -> None:
        """Delete the chosen model after the user agreed."""
        feature = self.item()
        if not feature or not feature.get("removal"):
            return
        self.detail.confirm.setEnabled(False)  # One click, one removal.
        self.detail.message.setText("Removing...")
        request = dict(action="remove_model", model=feature["model"])
        self.ask(request, self._removed, self._not_removed)

    def _removed(self, result: dict) -> None:
        self.detail.confirm.setEnabled(True)
        done = result["removed_model"]
        self.loaded(result, "ClipFlow no longer uses that folder." if done["kind"] == "forget" else
                    f"Removed {self.feature_label(result['model'])}. {amount(done['size'])} freed.")

    def _not_removed(self, error: str) -> None:
        self.detail.confirm.setEnabled(True)
        self.detail.message.setText(error)

    # Actions

    def act_on(self, item: QListWidgetItem) -> None:
        """Choose a card and run its next step."""
        self.list.setCurrentItem(item)
        self.act()

    def act(self) -> None:
        """The selected card's next step: download its model or open its editor."""
        data = self.item()
        if not data:
            return
        if data["kind"] == "api_key":
            self.detail.secret.setFocus()
            return
        if data["kind"] == "memory":
            self.open_memory()
            return
        if data["kind"] == "feature" and data.get("profile"):
            self.start_download(data["profile"])
            return
        if data["kind"] == "feature":
            if data["keys"]:
                self.detail.value.setFocus()
            if data["state"] == "install":
                self.detail.message.setText(data["note"])

    def save_key(self, remove: bool = False) -> None:
        """Save or remove the key of the chosen service."""
        data = self.item()
        if not data or data["kind"] != "api_key":
            return
        value = "" if remove else self.detail.secret.text()
        if not remove and not value.strip():
            self.detail.message.setText("Paste the key first.")
            return
        self.detail.secret.clear()
        self.detail.message.setText("Removing..." if remove else "Saving...")
        request = dict(action="api_key", key=data["key"], value=value)
        self.ask(request, self.loaded)

    def find_path(self) -> None:
        """Let the user pick a file or folder."""
        row = self.detail.editing
        if not row or row["kind"] == "system":
            return
        start = self.detail.value.text() or row.get("used") or ""
        if row["kind"] == "dir":
            chosen = QFileDialog.getExistingDirectory(self, row["label"], start)
        else:
            chosen = QFileDialog.getOpenFileName(self, row["label"], start)[0]
        if chosen:
            self.detail.value.setText(chosen)
            self.save(chosen)

    def save_choice(self) -> None:
        """Save the picked suggestion or the typed value."""
        text = self.detail.choice.currentText()
        index = self.detail.choice.findText(text)
        self.save(self.detail.choice.itemData(index) if index >= 0 else text)

    def save(self, value: str) -> None:
        """Save the value of the chosen setting."""
        row = self.detail.editing
        if not row or row["kind"] == "system":
            return
        self.detail.message.setText("Saving...")
        request = dict(action="setting", key=row["key"], value=value)
        self.ask(request, self._saved)

    def _saved(self, result: dict) -> None:
        saved = result.get("saved")
        self.loaded(dict(result, saved=None))
        if result.get("format"):
            self.formatted(result["format"])
        if saved:
            self.detail.message.setText(f"Saved {self.setting_label(saved)}.")

    def start_download(self, profile: str) -> None:
        """Start a model download in its own process; it keeps going if this panel or the player closes."""
        if (downloads.read(profile) or {}).get("state") == "running":
            self.detail.message.setText("This model is already downloading.")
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
            self.detail.message.setText("Could not start the download.")
            return
        self.running[profile] = dict(profile=profile, state="running", done=0, total=0, since=time.time())
        self.detail.message.setText(
            "Downloading. You can close this panel or the player; the download keeps going.")
        self.fill_cards()

    def check_downloads(self) -> None:
        """Read the download status files: show progress, and report and forget finished downloads."""
        found = downloads.read_all()
        before = {name: percent(data) for name, data in self.running.items()}
        running = {name: data for name, data in found.items() if data.get("state") == "running"}
        # A just-started download may not have written its file yet.
        news = []
        for name, data in self.running.items():
            if name in found or data.get("total"):
                continue
            if time.time() - data.get("since", 0) < downloads.STALE_SECONDS:
                running.setdefault(name, data)
            else:
                news.append(f"{self.feature_label(name)} download did not start.")
        for name, data in found.items():
            state = data.get("state")
            if state == "running":
                continue
            title = self.feature_label(name)
            if state == "done":
                news.append(f"{title} downloaded.")
            elif state == "failed":
                news.append(f"{title} download failed: {data.get('reason') or 'unknown'}.")
            else:
                news.append(f"{title} download stopped. Press Download to try again.")
            downloads.clear(name)
        self.running = running
        visible = not self.isHidden()
        if news:
            text = " ".join(news)
            if visible:
                self.detail.message.setText(text)
                self.ask(dict(action="settings"), lambda result: self.loaded(result, text))
            else:
                self.notify(text)
        elif running and not visible:
            self.notify(" ".join(f"Downloading {self.feature_label(name)} {percent(data)}"
                                       for name, data in running.items()))
        if visible and not news and before != {name: percent(data) for name, data in running.items()}:
            self.fill_cards()


def display_size(size: int) -> str:
    """Write a size in bytes with a suitable unit."""
    if size < 1000:
        return f"{size} B"
    return f"{round(size / 1000)} KB" if size < 1_000_000 else amount(size)


def folders(base: Path) -> dict[str, Path]:
    """Return the folders ClipFlow fills: cache, library and models."""
    base = base.resolve()
    cache = cache_root()
    return dict(
        cache=cache / "workspaces" / workspace_id(base) if cache else base / ".clipflow-cache",
        library=library_root() or base / ".clipflow-library",
        models=model_directory(None, base / ".clipflow-models" / "model").parent,
    )


# Approximate installed sizes in decimal MB for the default weights when no local measurement exists.
_MODEL_MB = {
    "whisper": 1600, "sound_search": 1200, "dialogue": 287, "demucs": 342, "masks": 526,
    "slow_motion": 32, "film": 207, "upscale_anime": 4, "upscale_general": 7,
    "upscale_realbasicvsr": 164, "semantic": 931,
}


def model_summary(features: list[dict]) -> str:
    """Use measured sizes where available and estimates for missing weights."""
    installed = total = 0
    estimated = False
    for feature in features:
        if feature["group"] != "local":
            continue
        size = (feature.get("removal") or {}).get("size")
        if not size:
            size = _MODEL_MB.get(feature["id"], 0) * 1_000_000
            estimated = True
        if feature["state"] == "ready":
            installed += size
        total += size
    prefix = "~" if estimated else ""
    return f"{display_size(installed)} installed  /  {prefix}{display_size(total)} total"


def _files(root: Path) -> Iterator[Path]:
    if not root.is_dir():
        return
    direct(root)
    for parent, dirs, names in os.walk(root):
        folder = Path(parent)
        dirs[:] = [name for name in dirs if (folder / name).resolve() == folder / name]
        for name in names:
            path = folder / name
            if not path.is_symlink() and path.is_file():
                yield path


def storage_summary(base: Path) -> str:
    """Count workspace previews and files in the library, cache and model folders once."""
    seen = set()
    total = 0
    for root in folders(base).values():
        for path in _files(root):
            if path not in seen:
                total += path.stat().st_size
                seen.add(path)
    for row in projects.scan(base):
        total += row.get("size", 0)
    return f"Storage used  {display_size(total)}"
