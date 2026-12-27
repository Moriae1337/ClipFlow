"""The settings panel: what works, what to set up next, and the raw values behind them on request."""

import sys
import time
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QProcess, QSignalBlocker, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from clipflow.core import graphics_trust
from clipflow.live.window.panels import storage
from clipflow.live.window.panels.settings_detail import HEALTH, STATES, SettingDetail, found_fix, key_line
from clipflow.live.window.widgets import (
    AMBER,
    CARD,
    DIM,
    GREEN,
    RED,
    SOFT,
    TEXT,
    Background,
    Panel,
    amount,
    card,
    label,
    selectable,
)
from clipflow.setup import connection

SECTIONS = tuple((name.lower(), name) for name in
                 ("General", "Editing", "Agent", "Models", "Services"))


# The short line a card shows; the full note is in the detail.
STATE_LINE = dict(download="model not downloaded", install="needs a Python package",
                  attention="not found where it should be")


def card_id(item: Optional[QListWidgetItem]) -> Optional[str]:
    data = item.data(Qt.ItemDataRole.UserRole) if item else None
    return (data.get("id") or data.get("key")) if data else None


def percent(download: dict) -> str:
    total = download.get("total") or 0
    return f"{min(99, int(100 * (download.get('done') or 0) / total))}%" if total else "..."


def size(download: dict) -> str:
    return f"{(download.get('done') or 0) / 1e6:.0f} of {download['total'] / 1e6:.0f} MB"


def open_text(path: str) -> bool:
    """Open a text file for editing and tell whether a program started."""
    if sys.platform == "win32":  # Windows often has no program for .md files.
        return QProcess.startDetached("notepad.exe", [str(Path(path))])[0]
    return QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class SettingsPanel(Panel):
    """Browse settings and review changes in a detail pane."""

    def __init__(self, parent, session, background: Background):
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
        body = QHBoxLayout()
        body.addWidget(self._build_sections())
        body.addSpacing(10)
        body.addWidget(self.list, 1)
        body.addSpacing(14)
        body.addWidget(self.detail, 1)
        self.layout_.addLayout(body, 1)
        self.nav.setCurrentRow(0)
        self.notify = lambda text: None  # The window shows download news while this panel is closed.
        self.formatted = lambda result: None  # The window shows a new size or rate under the picture.
        # The first look at models and keys loads their libraries, so do it before the panel is opened.
        self.early = Background()  # Its own thread: other panels do not wait for it.
        self.ahead = QTimer(self)
        self.ahead.setSingleShot(True)
        self.ahead.timeout.connect(self.prepare)
        self.ahead.start(1000)

    def fill_cards(self, chosen: Optional[str] = None):
        """List the cards of the open section and select `chosen`, or the card selected before."""
        with QSignalBlocker(self.list):
            self._populate(chosen or self.selected_id())
        self.detail.show_item()

    def _populate(self, chosen: Optional[str]):
        self.list.clear()
        if not self.result:
            return
        rows = self.rows()
        from clipflow.setup.settings import SECTIONS as PLACES

        section = self.section
        features = self.result.get("features") or []
        if section in ("models", "services"):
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
        for key, _ in PLACES.get(section, ()):
            self._row_card(rows[key])
        if section == "general":
            self._graphics_trust_card()
        elif section == "agent":
            self._agent_cards()
        ids = [card_id(self.list.item(i)) for i in range(self.list.count())]
        target = ids.index(chosen) if chosen and chosen in ids else next((i for i, key in enumerate(ids) if key), 0)
        if self.list.count():
            self.list.setCurrentRow(target)

    def _group(self, title):
        item = QListWidgetItem(title)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        item.setSizeHint(QSize(0, 28))
        self.list.addItem(item)

    def _card(self, data: dict, title: str, line: str, color: str, word: str, action: Optional[str] = None):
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
        return item

    def _key_card(self, row: dict):
        saved = row["environment"] or row["where"]
        color = GREEN if saved else DIM
        line = f"{row['use']} \u00b7 {key_line(row)}"
        self._card(dict(row, kind="api_key", id=row["key"]), row["label"], line, color,
                   "saved" if saved else "add key")

    def _feature_card(self, feature: dict):
        color, word, action = STATES[feature["state"]]
        line = STATE_LINE.get(feature["state"], feature["line"])
        rows = self.rows()
        if feature["state"] == "ready" and found_fix([rows[key] for key in feature["keys"] if key in rows]):
            color, word, action = AMBER, "agent only", "Move here"
        download = self.running.get(feature.get("profile") or "")
        if download:
            color, word, action = AMBER, percent(download), None
            line = "downloading" + (f", {size(download)}" if download.get("total") else "...")
        self._card(dict(feature, kind="feature"), feature["label"], line, color, word, action)

    def _row_card(self, row: dict):
        color, word = HEALTH[row["health"]]
        line = row.get("used") or row.get("note") or ""
        if row["kind"] == "choice":
            color, word = (GREEN, "your choice") if row["chosen"] else (DIM, "default")
        self._card(row, row["label"], line, color, word)

    def _system_card(self, key: str, title: str, line: str, health: str, word: Optional[str], note: str,
                     purpose: str, fix: Optional[dict] = None):
        color, default = HEALTH[health]
        data = dict(key=key, label=title, kind="system", health=health, note=note, purpose=purpose, fix=fix, status_text=word or default)
        self._card(data, title, line, color, word or default)

    def _memory_card(self):
        """Show how many rules are saved and whether the agent gets them."""
        row, memory = self.rows()["CLIPFLOW_MEMORY"], self.result["memory"]
        on = bool(memory["file"]) and row["state"] == "ready"
        count = memory["error"] or f"{len(memory['rules'])} of {memory['limit']} rules"
        line = "needs the Global folder" if not memory["file"] else count if on else f"off \u00b7 {count}"
        color = RED if memory["error"] else DIM if not on else AMBER if memory["warning"] else GREEN
        self._card(dict(row, kind="memory", on=on, memory=memory), row["label"], line, color, "off",
                   "Open" if memory["file"] else None)

    def _graphics_trust_card(self):
        on = graphics_trust.allowed()
        row = dict(key="system:graphics_trust", kind="graphics_trust", label="Graphics trust", on=on)
        self._card(row, row["label"], "Blender and HyperFrames", GREEN if on else DIM, "on" if on else "off")

    def _agent_cards(self):
        agent = self.result.get("agent") or {}
        if agent.get("connected") and agent.get("values"):
            labels = ", ".join(self.setting_label(key) for key in agent["values"])
            self._system_card("system:codex", "Codex", "has its own copy of some settings", "attention",
                              "Move here", f"Codex has its own {labels}. Move here so you both use the same.",
                              "Codex edits your video and reads your notes from here.",
                              fix=dict(label="Move here", move=True))
        elif agent.get("connected"):
            self._system_card("system:codex", "Codex", "ClipFlow setup found", "ready", "configured",
                              "",
                              "Codex edits your video and reads your notes from here.")
        else:
            self._system_card("system:codex", "Codex", "Setup required", "optional", "not configured",
                              "Add clipflow-mcp to Codex. The README has the command.",
                              "Codex edits your video and reads your notes from here.")
        claude = bool((self.result.get("claude") or {}).get("connected"))
        self._system_card("system:claude", "Claude Code", "ClipFlow setup found" if claude else "Setup required",
                          "ready" if claude else "optional", "configured" if claude else "not configured",
                          "" if claude else "Add clipflow-mcp to Claude Code. The README has the command.",
                          "Claude reads your notes. Check the sound yourself.")

    def _selection_changed(self, current, previous):
        if previous and current and card_id(current) != card_id(previous):
            self.detail.message.clear()
        self.detail.show_item()

    def graphics_trust(self):
        """Let the user allow or revoke graphics operations across all projects."""
        allowed = graphics_trust.allowed()
        try:
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Graphics trust")
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setIcon(QMessageBox.Icon.Warning)
            dialog.setText("Revoke graphics trust for all projects?" if allowed
                           else "Trust graphics in all projects?")
            dialog.setInformativeText(
                "Future requests will use standard approval checks. Blender Live sessions opened with "
                "Graphics trust will close on the next command. Running scripts will continue."
                if allowed else graphics_trust.WARNING
            )
            action = "Revoke trust" if allowed else "Allow for all projects"
            change = dialog.addButton(action, QMessageBox.ButtonRole.AcceptRole)
            dialog.addButton(QMessageBox.StandardButton.Cancel)
            dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
            dialog.exec()
            if dialog.clickedButton() != change:
                return
            if allowed:
                graphics_trust.revoke()
            else:
                graphics_trust.allow()
            self.detail.message.clear()
            self.fill_cards()
        except (OSError, RuntimeError, ValueError) as error:
            self.detail.message.setText(str(error))

    def _build_sections(self) -> QListWidget:
        """Make the list of sections on the left."""
        self.nav = QListWidget()
        self.nav.setFixedWidth(150)
        self.nav.setStyleSheet(f"QListWidget {{ background: transparent; border: none; }}"
                               f" QListWidget::item {{ padding-left: 8px; color: {SOFT}; }}"
                               f" QListWidget::item:selected {{ background: {CARD}; color: {TEXT};"
                               f" border-left: 2px solid {GREEN}; }}")
        for key, title in SECTIONS:
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setSizeHint(QSize(0, 34))
            self.nav.addItem(item)
        self.nav.currentItemChanged.connect(lambda item, _: item and self.show_section(
            item.data(Qt.ItemDataRole.UserRole)))
        return self.nav

    # Loading

    def ask(self, request: dict, then: Callable[[dict], None], failed: Optional[Callable[[str], None]] = None):
        """Send one request off the UI thread; an error is shown under the editor unless `failed` takes it."""
        self.background.call("settings", lambda: self.session.execute(request), then,
                             failed or self.detail.message.setText)

    def prepare(self):
        """Read the settings once in the background; opening the panel then shows them at once."""
        if not self.result:
            self.early.call("settings", lambda: self.session.execute(dict(action="settings")),
                            self.loaded, self.show_failure)

    def stop(self):
        """Stop reading before the window closes. Downloads keep going."""
        self.download_timer.stop()
        self.ahead.stop()
        self.early.close()

    def open(self):
        self.ahead.stop()
        super().open()
        if not self.result:  # Opened before `prepare` finished; the empty editor would show meanwhile.
            self.detail.hide()
            self.summary.setText("reading...")
        if "settings" not in self.early.handlers:
            self.ask(dict(action="settings"), self.loaded, self.show_failure)
        self.list.setFocus()

    def show_failure(self, error: str):
        """Say why the settings could not be read."""
        self.detail.show()
        self.summary.clear()
        self.detail.message.setText(error)

    def loaded(self, result, message: str = ""):
        chosen = result.get("saved") or self.selected_id()
        self.result = result
        self.detail.show()
        if result.get("saved"):
            self.detail.message.setText(f"Saved {self.setting_label(result['saved'])}.")
        elif result.get("saved_key"):
            self.detail.message.setText("Saved. The agent checks saved keys on its next online request.")
        elif result.get("removed_key"):
            self.detail.message.setText("Removed.")
        elif result.get("moved") is not None:
            self.detail.message.setText(self._moved_text(result["moved"]))
        else:
            self.detail.message.setText(message)
        broken = sum(feature["health"] == "attention" for feature in result.get("features") or [])
        self.summary.setText(f"{broken} to fix" if broken else "")
        self.fill_cards(chosen)
        self.refresh_space()

    def rows(self) -> dict[str, dict]:
        return {row["key"]: row for row in self.result.get("settings") or []}

    def setting_label(self, key: str) -> str:
        row = self.rows().get(key)
        return row["label"] if row else key

    def feature_label(self, profile: str) -> str:
        for feature in (self.result or {}).get("features") or []:
            if profile in (feature.get("profile"), feature.get("model"), feature["id"]):
                return feature["label"]
        return profile

    # Sections

    def show_section(self, key: str):
        self.section = key
        self.detail.message.clear()
        self.space.clear()
        self.fill_cards()
        self.refresh_space()

    def refresh_space(self):
        if not self.result:
            return
        if self.section == "models":
            self.space.setText(storage.model_summary(self.result["features"]))
        elif self.section == "general":
            base = self.session.base

            def ready(text):
                if self.section == "general":
                    self.space.setText(text)

            self.early.call("space", lambda: storage.summary(base), ready, lambda _: ready("Storage unavailable"))

    def test_connection(self):
        key = self.selected_id()
        name = self.item()["label"]
        if key != "openverse" and self.detail.secret.text():
            self.detail.message.setText("Save the new key before testing.")
            return

        def report(message):
            if self.selected_id() == key:
                self.detail.message.setText(f"{name} - {message}")
            self.detail.test.setEnabled(True)

        self.detail.test.setEnabled(False)
        self.detail.message.setText(f"Checking {name}...")
        self.early.call("connection", lambda: connection.check(key), report,
                        lambda _: report("Could not verify access."))

    # The selected card

    def selected_id(self) -> Optional[str]:
        return card_id(self.list.currentItem())

    def item(self) -> Optional[dict]:
        current = self.list.currentItem()
        return current.data(Qt.ItemDataRole.UserRole) if current else None

    def row(self) -> Optional[dict]:
        """The setting the editor changes now."""
        return self.detail.editing

    def open_memory(self):
        """Open the rules in a text editor."""
        def show(result):
            opened = open_text(result["path"])
            self.detail.message.setText("Save the file to change the rules. The agent reads them in its next session."
                                        if opened else f"Open it yourself: {result['path']}")
        self.ask(dict(action="memory_file"), show)

    def toggle_memory(self):
        data = self.item()
        if not data or data["kind"] != "memory":
            return
        request = dict(action="setting", key=data["key"], value="0" if data["on"] else "")
        text = f"Agent Memory is {'off' if data['on'] else 'on'}."
        self.ask(request, lambda result: self.loaded(dict(result, saved=None), text))

    def remove_model(self):
        feature = self.item()
        if not feature or not feature.get("removal"):
            return
        self.detail.confirm.setEnabled(False)  # One click, one removal.
        self.detail.message.setText("Removing...")
        request = dict(action="remove_model", model=feature["model"])
        self.ask(request, self._removed, self._not_removed)

    def _removed(self, result):
        self.detail.confirm.setEnabled(True)
        done = result["removed_model"]
        self.loaded(result, "ClipFlow no longer uses that folder." if done["kind"] == "forget" else
                    f"Removed {self.feature_label(result['model'])}. {amount(done['size'])} freed.")

    def _not_removed(self, error):
        self.detail.confirm.setEnabled(True)
        self.detail.message.setText(error)

    # Actions

    def act_on(self, item: QListWidgetItem):
        """Choose a card and run its next step."""
        self.list.setCurrentItem(item)
        self.act()

    def act(self):
        """The selected card's next step: download its model, apply a found fix, or open its editor."""
        data = self.item()
        if not data:
            return
        if data["kind"] == "api_key":
            self.detail.secret.setFocus()
            return
        if data["kind"] == "memory":
            self.open_memory()
            return
        if data["kind"] == "graphics_trust":
            self.graphics_trust()
            return
        if data["kind"] == "feature" and data.get("profile"):
            self.start_download(data["profile"])
            return
        parts = [self.rows()[key] for key in data["keys"]] if data["kind"] == "feature" else [data]
        fix = found_fix(parts)
        if fix and fix.get("move"):
            self.detail.message.setText("Moving...")
            self.ask(dict(action="move_agent_values"), self.loaded)
        elif fix:
            target = next(part for part in parts if part.get("fix") == fix)
            self.detail.editing = target
            self.save(fix["value"])
        elif data["kind"] == "feature":
            if data["keys"]:
                self.detail.value.setFocus()
            if data["state"] == "install":
                self.detail.message.setText(data["note"])

    def _moved_text(self, moved: dict) -> str:
        done = ", ".join(self.setting_label(key) for key in moved["moved"])
        kept = "; ".join(f"{self.setting_label(key)} stays there: {why}" for key, why in moved["kept"].items())
        text = f"Moved {done}. Restart the agent to use this file." if done else "Nothing to move."
        return f"{text} {kept}".strip()

    def save_key(self, remove: bool = False):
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

    def find(self):
        row = self.row()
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

    def save_choice(self):
        """Save the picked suggestion or the typed value."""
        text = self.detail.choice.currentText()
        index = self.detail.choice.findText(text)
        self.save(self.detail.choice.itemData(index) if index >= 0 else text)

    def save(self, value: str):
        row = self.row()
        if not row or row["kind"] == "system":
            return
        self.detail.message.setText("Saving...")
        request = dict(action="setting", key=row["key"], value=value)
        self.ask(request, self._saved)

    def _saved(self, result):
        # Keep the selected card (a feature keeps its id) rather than jumping to the saved setting.
        chosen = self.selected_id()
        saved = result.get("saved")
        self.loaded(dict(result, saved=None))
        if result.get("format"):
            self.formatted(result["format"])
        if saved:
            self.detail.message.setText(f"Saved {self.setting_label(saved)}.")
        if chosen:
            self.fill_cards(chosen)

    def start_download(self, profile: str):
        """Start a model download in its own process; it keeps going if this panel or the player closes."""
        from clipflow.setup import downloads as download_status

        if (download_status.read(profile) or {}).get("state") == "running":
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

    def check_downloads(self):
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
            download_status.clear(name)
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
