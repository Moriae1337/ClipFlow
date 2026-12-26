"""The settings panel: what works, what to set up next, and the raw values behind them on request."""

import sys
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QProcess, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
)

from clipflow.core import graphics_trust
from clipflow.live.window.panels import storage
from clipflow.live.window.panels.model_downloads import ModelDownloads
from clipflow.live.window.panels.settings_cards import SettingsCards, card_id, found_fix
from clipflow.live.window.panels.settings_detail import SettingDetail
from clipflow.live.window.widgets import (
    CARD,
    GREEN,
    RED,
    SOFT,
    TEXT,
    Background,
    Panel,
    amount,
    label,
    selectable,
)
from clipflow.setup import connection

SECTIONS = tuple((name.lower(), name) for name in
                 ("General", "Editing", "Agent", "Models", "Services"))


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
        self.cards = SettingsCards(self)
        self.detail = SettingDetail(self)
        self.downloads = ModelDownloads(self)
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
            self.cards.fill()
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
        self.downloads.watch.stop()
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
        self.cards.fill(chosen)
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
        self.cards.fill()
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
            self.downloads.start(data["profile"])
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
            self.cards.fill(chosen)
