"""The settings panel: what works, what to set up next, and the raw values behind them on request."""

import sys
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QProcess, QSize, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from clipflow.interfaces.commands.live_qt_panels import (
    AMBER,
    CARD,
    DIM,
    GREEN,
    RED,
    SOFT,
    TEXT,
    Background,
    Panel,
    _card,
    _same,
    button,
    illustration,
    label,
    selectable,
)

HEALTH = dict(ready=(GREEN, "ready"), attention=(RED, "fix"), optional=(DIM, "optional"))
SECTIONS = (("integrations", "Integrations"), ("general", "General"))
# The state of a feature, its colour and the word or button its card shows.
STATES = dict(ready=(GREEN, "ready", None), download=(AMBER, "", "Download"), install=(DIM, "", "How to install"),
              attention=(RED, "", "Fix"), setup=(DIM, "", "Set up"))
# The short line a card shows; the full note is in the detail.
STATE_LINE = dict(download="model not downloaded", install="needs a Python package",
                  attention="not found where it should be")
STATE_TEXT = dict(ready="Ready", download="Model not downloaded", install="Needs a Python package",
                  attention="Needs attention", setup="Not set up")


def _percent(download: dict) -> str:
    total = download.get("total") or 0
    return f"{min(99, int(100 * (download.get('done') or 0) / total))}%" if total else "..."


def _size(download: dict) -> str:
    return f"{(download.get('done') or 0) / 1e6:.0f} of {download['total'] / 1e6:.0f} MB"


class SettingsPanel(Panel):
    """Features with one state and one next step each; folders, library, agent and system in their own sections.

    Raw paths, variable names and debug options show only with "advanced" on.
    """

    def __init__(self, parent, session, background: Background):
        super().__init__("Settings", parent)
        self.session, self.background = session, background
        self.result: dict = {}
        self.section = "integrations"
        self.editing: Optional[dict] = None  # The setting row the editor changes.
        self.summary = QHBoxLayout()
        self.summary.setSpacing(18)
        self.header.addSpacing(16)
        self.header.addLayout(self.summary)
        self.header.addStretch(1)
        self.advanced = QCheckBox("advanced")
        self.advanced.setToolTip("Show folders, variable names and debug options")
        self.advanced.toggled.connect(lambda _: self.fill())
        self.header.addWidget(self.advanced)
        body = QHBoxLayout()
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
        body.addWidget(self.nav)
        body.addSpacing(10)
        self.list = selectable(QListWidget())
        self.list.currentItemChanged.connect(lambda *_: self.show_item())
        body.addWidget(self.list, 1)
        body.addSpacing(14)
        detail = QVBoxLayout()
        detail.setSpacing(6)
        top = QHBoxLayout()
        self.art = QLabel()
        self.art.setFixedSize(132, 66)
        self.art.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.art.setStyleSheet(f"background: {CARD};")
        heading = QVBoxLayout()
        self.name = label("", TEXT, 15)
        self.state = label("", GREEN, wrap=True)
        heading.addWidget(self.name)
        heading.addWidget(self.state)
        heading.addStretch(1)
        top.addWidget(self.art)
        top.addSpacing(10)
        top.addLayout(heading, 1)
        self.note = label("", SOFT, wrap=True)
        self.action = button("", GREEN)
        self.action.clicked.connect(self.act)
        self.purpose = label("", SOFT, wrap=True)
        self.part = QComboBox()
        self.part.currentIndexChanged.connect(lambda _: self._edit_part())
        self.used = label("", TEXT, wrap=True)
        self.used.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.editor_title = label("CHANGE", GREEN, 11)
        self.value = QLineEdit()
        self.value.returnPressed.connect(lambda: self.save(self.value.text()))
        self.toggle = QCheckBox("on")
        self.toggle.clicked.connect(lambda on: self.save("1" if on else "0"))
        actions = QHBoxLayout()
        self.browse = button("browse")
        self.browse.clicked.connect(self.find)
        self.save_button = button("save", GREEN)
        self.save_button.clicked.connect(lambda: self.save(self.value.text()))
        self.reset = button("use default")
        self.reset.clicked.connect(lambda: self.save(""))
        for widget in (self.browse, self.save_button, self.reset):
            actions.addWidget(widget)
        actions.addStretch(1)
        self.source = label("", AMBER, 11, wrap=True)
        self.key = label("", DIM, 11)
        self.message = label("", SOFT, wrap=True)
        action_row = QHBoxLayout()
        action_row.addWidget(self.action)
        action_row.addStretch(1)
        detail.addLayout(top)
        detail.addSpacing(6)
        detail.addWidget(self.note)
        detail.addLayout(action_row)
        detail.addWidget(self.purpose)
        detail.addSpacing(8)
        for widget in (self.part, self.used, self.editor_title, self.value, self.toggle):
            detail.addWidget(widget)
        detail.addLayout(actions)
        # API keys: typed hidden, never shown back.
        self.secret = QLineEdit()
        self.secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.secret.setPlaceholderText("paste the key")
        self.secret.returnPressed.connect(self.save_key)
        key_actions = QHBoxLayout()
        self.secret_save = button("save", GREEN)
        self.secret_save.clicked.connect(self.save_key)
        self.secret_remove = button("remove")
        self.secret_remove.clicked.connect(lambda: self.save_key(remove=True))
        key_actions.addWidget(self.secret_save)
        key_actions.addWidget(self.secret_remove)
        key_actions.addStretch(1)
        detail.addWidget(self.secret)
        detail.addLayout(key_actions)
        self.key_widgets = (self.secret, self.secret_save, self.secret_remove)
        for widget in (self.source, self.message):
            detail.addWidget(widget)
        detail.addStretch(1)
        detail.addWidget(self.key)
        body.addLayout(detail, 1)
        self.layout_.addLayout(body, 1)
        self.file = label("", DIM, 11, wrap=True)
        self.layout_.addWidget(self.file)
        self.editors = (self.used, self.editor_title, self.value, self.toggle, self.browse, self.save_button,
                        self.reset)
        self.nav.setCurrentRow(0)
        self.downloads: dict[str, dict] = {}
        self.notify = lambda text: None  # The window shows download news while this panel is closed.
        self.watch = QTimer(self)
        self.watch.timeout.connect(self.check_downloads)
        self.watch.start(1000)

    # Loading -----------------------------------------------------------------------------

    def open(self):
        super().open()
        self.message.setText("Reading settings...")
        self.background.call("settings", lambda: self.session.execute(dict(action="settings")), self.loaded,
                             self.message.setText)
        self.list.setFocus()

    def loaded(self, result, message: str = ""):
        chosen = result.get("saved") or self.selected_id()
        self.result = result
        if result.get("saved"):
            self.message.setText(f"Saved {self._label(result['saved'])}.")
        elif result.get("saved_key"):
            self.message.setText("Saved. The agent uses it after its next restart.")
        elif result.get("removed_key"):
            self.message.setText("Removed.")
        elif result.get("moved") is not None:
            self.message.setText(self._moved_text(result["moved"]))
        else:
            self.message.setText(message)
        self.file.setText(f"Saved in {result['file']}. ClipFlow commands and the agent read this file; "
                          "a value set in the environment wins over it.")
        counts = dict(ready=0, attention=0, optional=0)
        for feature in result.get("features") or []:
            counts[feature["health"]] += 1
        while self.summary.count():
            self.summary.takeAt(0).widget().deleteLater()
        for health, word in (("ready", "features ready"), ("attention", "need attention"),
                             ("optional", "not set up")):
            if counts[health] or health == "ready":
                self.summary.addWidget(label(f"{counts[health]} {word}", HEALTH[health][0]))
        self.fill(chosen)

    def _rows(self) -> dict[str, dict]:
        return {row["key"]: row for row in self.result.get("settings") or []}

    def _label(self, key: str) -> str:
        row = self._rows().get(key)
        return row["label"] if row else key

    # Sections ----------------------------------------------------------------------------

    def show_section(self, key: str):
        self.section = key
        self.fill()

    def fill(self, chosen: Optional[str] = None):
        chosen = chosen or self.selected_id()
        self.list.clear()
        if not self.result:
            return
        rows = self._rows()
        advanced = self.advanced.isChecked()
        from clipflow.application.settings import SECTIONS as PLACES

        if self.section == "integrations":
            features = self.result.get("features") or []
            self._header("On this computer")
            for feature in features:
                if feature.get("group", "local") == "local":
                    self._feature_card(feature)
            self._header("Online services")
            for feature in features:
                if feature.get("group") == "online":
                    self._feature_card(feature)
            for row in self.result.get("keys") or []:
                self._key_card(row)
        elif self.section == "general":
            for name in ("storage", "library"):
                self._header("Files" if name == "storage" else "Library")
                for key, hidden in PLACES[name]:
                    if advanced or not hidden:
                        self._row_card(rows[key])
            self._header("Agent")
            self._agent_cards(rows)
            if advanced:
                self._header("Debug")
                for key, _ in PLACES["options"]:
                    self._row_card(rows[key])
        ids = [self._id(self.list.item(i)) for i in range(self.list.count())]
        target = ids.index(chosen) if chosen in ids else next((i for i, key in enumerate(ids) if key), 0)
        if self.list.count():
            self.list.setCurrentRow(target)
        self.show_item()

    def _header(self, title: str):
        header = QListWidgetItem(title.upper())
        header.setFlags(Qt.ItemFlag.NoItemFlags)
        header.setForeground(QColor(GREEN))
        header.setSizeHint(QSize(0, 28))
        self.list.addItem(header)

    def _card(self, data: dict, title: str, line: str, color: str, word: str, action: Optional[str] = None):
        frame, layout = _card(CARD)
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
            press.clicked.connect(lambda _=False, it=item: (self.list.setCurrentItem(it), self.act()))
            layout.addWidget(press)
        else:
            layout.addWidget(label(word, color, 12))
        self.list.addItem(item)
        self.list.setItemWidget(item, frame)
        return item

    @staticmethod
    def _key_line(row: dict) -> str:
        tail = f" \u2026{row['tail']}" if row["tail"] else ""
        if row["environment"]:
            return f"set in the environment{tail}"
        if row["where"] == "keyring":
            return f"saved{tail}"
        if row["where"] == "file":
            return f"saved in a file{tail}"
        return "no key"

    def _key_card(self, row: dict):
        saved = row["environment"] or row["where"]
        color = GREEN if saved else DIM
        line = f"{row['use']} \u00b7 {self._key_line(row)}"
        self._card(dict(row, kind="api_key", id=row["key"]), row["label"], line, color,
                   "saved" if saved else "add key")

    def _feature_card(self, feature: dict):
        color, word, action = STATES[feature["state"]]
        line = STATE_LINE.get(feature["state"], feature["line"])
        rows = self._rows()
        if feature["state"] == "ready" and self._fix([rows[key] for key in feature["keys"] if key in rows]):
            color, word, action = AMBER, "agent only", "Move here"
        download = self.downloads.get(feature.get("profile") or "")
        if download:
            color, word, action = AMBER, _percent(download), None
            line = "downloading" + (f", {_size(download)}" if download.get("total") else "...")
        self._card(dict(feature, kind="feature"), feature["label"], line, color, word, action)

    def _row_card(self, row: dict):
        color, word = HEALTH[row["health"]]
        if row["kind"] == "flag":
            word = "on" if row["state"] == "ready" else "off"
        used = row.get("used") or ""
        line = used if self.advanced.isChecked() else ""
        line = line or ("Works without setup." if row["state"] == "builtin" else used or row.get("note") or "")
        self._card(row, row["label"], line, color, word)

    def _system_card(self, key: str, title: str, line: str, health: str, word: Optional[str], note: str,
                     purpose: str, fix: Optional[dict] = None):
        color, default = HEALTH[health]
        data = dict(key=key, label=title, kind="system", health=health, note=note, purpose=purpose, fix=fix)
        self._card(data, title, line, color, word or default)

    def _agent_cards(self, rows: dict):
        agent = self.result.get("agent") or {}
        if agent.get("connected") and agent.get("values"):
            labels = ", ".join(self._label(key) for key in agent["values"])
            self._system_card("system:codex", "Codex", "has its own copy of some settings", "attention",
                              "Move here", f"Its config also sets {labels}. Move them here so the agent, "
                              "commands and this player share one place.",
                              "The agent edits through ClipFlow's tools and reads your notes from this player.",
                              fix=dict(label="Move here", move=True))
        elif agent.get("connected"):
            self._system_card("system:codex", "Codex", "ClipFlow's MCP server is set up", "ready", "connected",
                              f"Codex starts ClipFlow from {agent['config']}.",
                              "The agent edits through ClipFlow's tools and reads your notes from this player.")
        else:
            self._system_card("system:codex", "Codex", "not connected", "optional", None,
                              "Add clipflow-mcp to the agent's MCP servers; the README shows the command.",
                              "The agent edits through ClipFlow's tools and reads your notes from this player.")
        spaces = self.result.get("workspaces") or {}
        self._system_card("system:workspaces", "Workspaces", f"{len(spaces)} registered" if spaces else
                          "none registered", "ready" if spaces else "optional", str(len(spaces)) if spaces else None,
                          "; ".join(f"{k} = {v}" for k, v in spaces.items()) or
                          "None registered yet. Add one with: clipflow workspace add NAME PATH",
                          "Named project folders the agent can open by name.")

    # Detail ------------------------------------------------------------------------------

    @staticmethod
    def _id(item: Optional[QListWidgetItem]) -> Optional[str]:
        data = item.data(Qt.ItemDataRole.UserRole) if item else None
        return (data.get("id") or data.get("key")) if data else None

    def selected_id(self) -> Optional[str]:
        return self._id(self.list.currentItem())

    def item(self) -> Optional[dict]:
        current = self.list.currentItem()
        return current.data(Qt.ItemDataRole.UserRole) if current else None

    def row(self) -> Optional[dict]:
        """The setting the editor changes now."""
        return self.editing

    def show_item(self):
        data = self.item()
        self.editing = None
        self.part.blockSignals(True)
        self.part.clear()
        self.part.blockSignals(False)
        self.part.hide()
        if not data:
            for widget in (self.name, self.state, self.note, self.purpose, self.source, self.key):
                widget.setText("")
            self.action.hide()
            for widget in self.editors + self.key_widgets:
                widget.hide()
            self.art.hide()
            return
        for widget in self.key_widgets:
            widget.setVisible(data["kind"] == "api_key")
        if data["kind"] == "feature":
            self._show_feature(data)
        elif data["kind"] == "api_key":
            self._show_key(data)
        else:
            self._show_row(data, data)

    def _show_key(self, row: dict):
        saved = row["environment"] or row["where"]
        self.art.hide()
        self.action.hide()
        for widget in self.editors:
            widget.hide()
        self.name.setText(row["label"])
        self.state.setStyleSheet(f"color: {GREEN if saved else DIM};")
        self.state.setText(self._key_line(row).capitalize())
        self.purpose.setText(row["purpose"])
        store = self.result.get("key_store") or ""
        if row["environment"]:
            self.note.setText(f"{row['key']} is set in the environment; it wins over a key saved here.")
        elif row["where"] == "file":
            self.note.setText("Stored in a file only you can read, because this computer has no credential store.")
        else:
            self.note.setText(f"Keys are kept in {store}, not in the settings file.")
        self.secret.clear()
        self.secret_remove.setVisible(row["where"] in ("keyring", "file"))
        self.key.setText(f"Variable: {row['key']}" if self.advanced.isChecked() else "")
        self.source.setText("")

    def _show_feature(self, feature: dict):
        rows = self._rows()
        parts = [rows[key] for key in feature["keys"]]
        color = STATES[feature["state"]][0]
        self.art.show()
        self.art.setPixmap(illustration(feature["keys"][0] if feature["keys"] else feature["id"], 128))
        self.name.setText(feature["label"])
        self.state.setStyleSheet(f"color: {color};")
        self.state.setText(STATE_TEXT[feature["state"]])
        self.note.setText(feature["note"])
        action = STATES[feature["state"]][2]
        self.action.setVisible(bool(action) and feature["state"] in ("download", "attention") and
                               bool(feature.get("profile") or self._fix(parts)))
        self.action.setText("Download" if feature.get("profile") else (self._fix(parts) or {}).get("label", ""))
        self.purpose.setText(" ".join(dict.fromkeys(part["purpose"] for part in parts)) or feature.get("purpose", ""))
        self.part.blockSignals(True)
        for part in parts:
            self.part.addItem(part["label"], part["key"])
        first = next((i for i, part in enumerate(parts) if part["health"] != "ready"), 0)
        self.part.setCurrentIndex(first)
        self.part.blockSignals(False)
        self.part.setVisible(len(parts) > 1)
        self._edit_part()

    @staticmethod
    def _fix(parts: list[dict]) -> Optional[dict]:
        return next((part["fix"] for part in parts if part.get("fix")), None)

    def _edit_part(self):
        key = self.part.currentData()
        row = self._rows().get(key) if key else None
        if row:
            self._editor(row)
        else:  # FFmpeg, MiniLM and Openverse have nothing to type in.
            self.editing = None
            for widget in self.editors:
                widget.hide()
            self.key.setText("")
            self.source.setText("")

    def _show_row(self, row: dict, shown: dict):
        system = row["kind"] == "system"
        color, _ = HEALTH[row["health"]]
        self.art.setVisible(not system)
        if not system:
            self.art.setPixmap(illustration(row["key"], 128))
        self.name.setText(row["label"])
        self.state.setStyleSheet(f"color: {color};")
        self.state.setText({"ready": "Ready", "attention": "Needs attention", "optional": "Optional, off"}[
            row["health"]])
        self.note.setText(row.get("note") or "")
        fix = row.get("fix")
        self.action.setVisible(bool(fix))
        self.action.setText(fix["label"] if fix else "")
        self.purpose.setText(row.get("purpose") or "")
        if system:
            self.editing = None
            for widget in self.editors:
                widget.hide()
            self.key.setText("")
            self.source.setText("")
            return
        self._editor(row)

    def _editor(self, row: dict):
        """Point the editor at one setting; paths and variable names only with "advanced" on."""
        self.editing = row
        advanced = self.advanced.isChecked()
        flag = row["kind"] == "flag"
        used = row.get("used") or ""
        self.used.setVisible(bool(used) and not flag)
        self.used.setText(f"Uses {used}" + (f"  ({row['source']})" if advanced and row.get("source") else ""))
        self.editor_title.show()
        self.value.setVisible(not flag)
        self.browse.setVisible(not flag)
        self.save_button.setVisible(not flag)
        self.reset.show()
        self.toggle.setVisible(flag)
        self.toggle.setChecked(row["state"] == "ready")
        self.value.setText(row.get("value") or "")
        self.value.setPlaceholderText(used or "not set")
        self.key.setText(f"Variable: {row['key']}" if advanced else "")
        notes = []
        if advanced and row.get("environment") and row.get("value") and not _same(row["environment"], row["value"]):
            notes.append(f"The environment sets {row['environment']}; it wins over the value saved here.")
        if advanced and row.get("agent") and not _same(row["agent"], used):
            state = "found" if row.get("agent_state") == "ready" else "not found"
            notes.append(f"The agent's config uses {row['agent']} ({state}).")
        self.source.setText("\n".join(notes))

    # Actions -----------------------------------------------------------------------------

    def download(self, profile: str):
        """Start a model download in its own process; it keeps going if this panel or the player closes."""
        from clipflow.application import download_status

        if (download_status.read(profile) or {}).get("state") == "running":
            self.message.setText("This model is already downloading.")
            return
        python = Path(sys.executable)
        quiet = python.with_name("pythonw.exe")  # No console window on Windows.
        program = quiet if sys.platform == "win32" and quiet.is_file() else python
        started, _ = QProcess.startDetached(str(program), ["-m", "clipflow.application.model_setup", profile])
        if not started:
            self.message.setText("Could not start the download.")
            return
        self.downloads[profile] = dict(profile=profile, state="running", done=0, total=0, since=time.time())
        self.message.setText("Downloading. You can close this panel or the player; the download keeps going.")
        self.fill()

    def check_downloads(self):
        """Read the download status files: show progress, and report and forget finished downloads."""
        from clipflow.application import download_status

        found = download_status.read_all()
        before = {name: _percent(data) for name, data in self.downloads.items()}
        running = {name: data for name, data in found.items() if data.get("state") == "running"}
        # A just-started download may not have written its file yet.
        news = []
        for name, data in self.downloads.items():
            if name in found or data.get("total"):
                continue
            if time.time() - data.get("since", 0) < download_status.STALE_SECONDS:
                running.setdefault(name, data)
            else:
                news.append(f"{self._feature_label(name)} download did not start.")
        for name, data in found.items():
            state = data.get("state")
            if state == "running":
                continue
            title = self._feature_label(name)
            if state == "done":
                news.append(f"{title} downloaded.")
            elif state == "failed":
                news.append(f"{title} download failed: {data.get('reason') or 'unknown'}.")
            else:
                news.append(f"{title} download stopped. Press Download to try again.")
            download_status.clear(name)
        self.downloads = running
        visible = not self.isHidden()
        if news:
            text = " ".join(news)
            self.message.setText(text) if visible else self.notify(text)
            if visible:
                self.background.call("settings", lambda: self.session.execute(dict(action="settings")),
                                     lambda result: self.loaded(result, text), self.message.setText)
        elif running and not visible:
            self.notify(" ".join(f"Downloading {self._feature_label(n)} {_percent(d)}" for n, d in running.items()))
        if visible and not news and before != {name: _percent(data) for name, data in running.items()}:
            self.fill()

    def _feature_label(self, profile: str) -> str:
        for feature in (self.result or {}).get("features") or []:
            if profile in (feature.get("profile"), feature["id"]):
                return feature["label"]
        return profile

    def act(self):
        """The selected card's next step: download its model, apply a found fix, or open its editor."""
        data = self.item()
        if not data:
            return
        if data["kind"] == "api_key":
            self.secret.setFocus()
            return
        if data["kind"] == "feature" and data.get("profile"):
            self.download(data["profile"])
            return
        parts = [self._rows()[key] for key in data["keys"]] if data["kind"] == "feature" else [data]
        fix = self._fix(parts)
        if fix and fix.get("move"):
            self.message.setText("Moving...")
            self.background.call("settings", lambda: self.session.execute(dict(action="move_agent_values")),
                                 self.loaded, self.message.setText)
        elif fix:
            target = next(part for part in parts if part.get("fix") == fix)
            self.editing = target
            self.save(fix["value"])
        elif data["kind"] == "feature":
            if data["keys"]:
                self.value.setFocus()
            if data["state"] == "install":
                self.message.setText(data["note"])

    def _moved_text(self, moved: dict) -> str:
        done = ", ".join(self._label(key) for key in moved["moved"])
        kept = "; ".join(f"{self._label(key)} stays there: {why}" for key, why in moved["kept"].items())
        text = f"Moved {done}. Restart the agent to use this file." if done else "Nothing to move."
        return f"{text} {kept}".strip()

    def save_key(self, remove: bool = False):
        data = self.item()
        if not data or data["kind"] != "api_key":
            return
        value = "" if remove else self.secret.text()
        if not remove and not value.strip():
            self.message.setText("Paste the key first.")
            return
        self.secret.clear()
        self.message.setText("Removing..." if remove else "Saving...")
        request = dict(action="api_key", key=data["key"], value=value)
        self.background.call("settings", lambda: self.session.execute(request), self.loaded, self.message.setText)

    def find(self):
        row = self.row()
        if not row or row["kind"] in ("flag", "system"):
            return
        start = self.value.text() or row.get("used") or ""
        if row["kind"] == "dir":
            chosen = QFileDialog.getExistingDirectory(self, row["label"], start)
        else:
            chosen = QFileDialog.getOpenFileName(self, row["label"], start)[0]
        if chosen:
            self.value.setText(chosen)
            self.save(chosen)

    def save(self, value: str):
        row = self.row()
        if not row or row["kind"] == "system":
            return
        self.message.setText("Saving...")
        request = dict(action="setting", key=row["key"], value=value)
        self.background.call("settings", lambda: self.session.execute(request), self._saved, self.message.setText)

    def _saved(self, result):
        # Keep the selected card (a feature keeps its id) rather than jumping to the saved setting.
        chosen = self.selected_id()
        saved = result.get("saved")
        self.loaded(dict(result, saved=None))
        if saved:
            self.message.setText(f"Saved {self._label(saved)}.")
        if chosen:
            self.fill(chosen)
