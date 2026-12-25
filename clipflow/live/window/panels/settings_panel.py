"""The settings panel: what works, what to set up next, and the raw values behind them on request."""

import sys
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QProcess, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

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
    button,
    card,
    illustration,
    label,
    same_path,
    selectable,
)

HEALTH = dict(ready=(GREEN, "ready"), attention=(RED, "fix"), optional=(DIM, "optional"))
SECTIONS = (("general", "General"), ("editing", "Editing"), ("models", "Models"), ("services", "Services"))
# The state of a feature, its colour and the word or button its card shows.
STATES = dict(ready=(GREEN, "ready", None), download=(AMBER, "", "Download"), install=(DIM, "", "How to install"),
              attention=(RED, "", "Fix"), setup=(DIM, "", "Set up"))
# The short line a card shows; the full note is in the detail.
STATE_LINE = dict(download="model not downloaded", install="needs a Python package",
                  attention="not found where it should be")
STATE_TEXT = dict(ready="Ready", download="Model not downloaded", install="Needs a Python package",
                  attention="Needs attention", setup="Not set up")
SHOWN_RULES = 8  # More would push the buttons below out of the panel; the file has them all.


def _percent(download: dict) -> str:
    total = download.get("total") or 0
    return f"{min(99, int(100 * (download.get('done') or 0) / total))}%" if total else "..."


def _size(download: dict) -> str:
    return f"{(download.get('done') or 0) / 1e6:.0f} of {download['total'] / 1e6:.0f} MB"


def open_text(path: str) -> bool:
    """Open a text file for editing and tell whether a program started."""
    if sys.platform == "win32":  # Windows often has no program for .md files.
        return QProcess.startDetached("notepad.exe", [str(Path(path))])[0]
    return QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class SettingsPanel(Panel):
    """General, editing, model and service settings in their own sections; each feature has one state and one next step.

    A working program keeps its path behind "Change location"; a model shows one only when it is missing.
    Settings that rarely change stay in the settings file and appear here only when they are broken.
    """

    def __init__(self, parent, session, background: Background):
        super().__init__("Settings", parent)
        self.session, self.background = session, background
        self.result: dict = {}
        self.section = SECTIONS[0][0]
        self.editing: Optional[dict] = None  # The setting row the editor changes.
        self.summary = label("", RED)  # Only what is broken; each card shows its own state.
        self.header.addSpacing(16)
        self.header.addWidget(self.summary)
        self.header.addStretch(1)
        self.list = selectable(QListWidget())
        self.list.currentItemChanged.connect(lambda *_: self.show_item())
        body = QHBoxLayout()
        body.addWidget(self._build_sections())
        body.addSpacing(10)
        body.addWidget(self.list, 1)
        body.addSpacing(14)
        body.addWidget(self._build_detail(), 1)
        self.layout_.addLayout(body, 1)
        self.nav.setCurrentRow(0)
        self.downloads: dict[str, dict] = {}
        self.notify = lambda text: None  # The window shows download news while this panel is closed.
        self.formatted = lambda result: None  # The window shows a new size or rate under the picture.
        self.watch = QTimer(self)
        self.watch.timeout.connect(self.check_downloads)
        self.watch.start(1000)
        # The first look at models and keys loads their libraries, so do it before the panel is opened.
        self.early = Background()  # Its own thread: other panels do not wait for it.
        self.ahead = QTimer(self)
        self.ahead.setSingleShot(True)
        self.ahead.timeout.connect(self.prepare)
        self.ahead.start(1000)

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

    def _build_detail(self) -> QWidget:
        """Make the right column, which shows and edits the selected card."""
        side = self.side = QWidget()
        side.setMinimumWidth(320)  # A long path must not squeeze the list; both columns keep their share.
        detail = QVBoxLayout(side)
        detail.setContentsMargins(0, 0, 0, 0)
        detail.setSpacing(6)
        detail.addLayout(self._build_heading())
        detail.addSpacing(6)
        self._add_actions(detail)
        self._add_removal(detail)
        detail.addSpacing(8)
        self._add_editor(detail)
        self._add_key_editor(detail)
        self.source = label("", AMBER, 11, wrap=True)
        self.message = label("", SOFT, wrap=True)
        for widget in (self.source, self.message):
            detail.addWidget(widget)
        detail.addStretch(1)
        return side

    def _build_heading(self) -> QHBoxLayout:
        """Make the picture, name and state of the selected card."""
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
        return top

    def _add_actions(self, detail: QVBoxLayout):
        """Add the note, the next step and the buttons that move or remove a tool."""
        self.note = label("", SOFT, wrap=True)
        detail.addWidget(self.note)
        self.action = button("", GREEN)
        self.action.clicked.connect(self.act)
        action_row = QHBoxLayout()
        action_row.addWidget(self.action)
        self.toggle = button("")
        self.toggle.clicked.connect(self.toggle_memory)
        action_row.addWidget(self.toggle)
        action_row.addStretch(1)
        detail.addLayout(action_row)
        self.purpose = label("", SOFT, wrap=True)
        self.purpose.setTextFormat(Qt.TextFormat.PlainText)  # It also shows the user's own rules.
        detail.addWidget(self.purpose)
        self.change = button("Change location")
        self.change.clicked.connect(self.change_location)
        self.remove_button = button("Remove")
        self.remove_button.clicked.connect(self.ask_removal)
        change_row = QHBoxLayout()
        change_row.addWidget(self.change)
        change_row.addWidget(self.remove_button)
        change_row.addStretch(1)
        detail.addLayout(change_row)

    def _add_removal(self, detail: QVBoxLayout):
        """Add the question asked before a model is removed."""
        # Removal asks here first: what stops working, how much it frees and where.
        self.warning = label("", AMBER, wrap=True)
        self.confirm = button("", RED)
        self.confirm.clicked.connect(self.remove_model)
        self.keep = button("Keep it")
        self.keep.clicked.connect(lambda: self.show_item())
        confirm_row = QHBoxLayout()
        confirm_row.addWidget(self.confirm)
        confirm_row.addWidget(self.keep)
        confirm_row.addStretch(1)
        detail.addWidget(self.warning)
        detail.addLayout(confirm_row)
        self.removal_widgets = (self.remove_button, self.warning, self.confirm, self.keep)

    def _add_editor(self, detail: QVBoxLayout):
        """Add the fields that change one setting: a choice, a typed value or a path."""
        self.part = QComboBox()
        self.part.currentIndexChanged.connect(lambda _: self._edit_part())
        self.used = label("", TEXT, wrap=True)
        self.used.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.editor_title = label("CHANGE", GREEN, 11)
        self.value = QLineEdit()
        self.value.returnPressed.connect(lambda: self.save(self.value.text()))
        # Editing defaults are picked from a list and saved at once; some also take a typed value.
        self.choice = QComboBox()
        self.choice.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.choice.activated.connect(lambda _: self.save_choice())
        self.hint = label("", DIM, 11, wrap=True)
        self.choice_save = button("save", GREEN)
        self.choice_save.clicked.connect(self.save_choice)
        arrow = Path(__file__).with_name("arrow.svg").as_posix()
        for box in (self.part, self.choice):  # The arrow says there is a list, also beside a typed value.
            box.setStyleSheet(f'QComboBox::drop-down {{ border: none; width: 26px; }}'
                              f' QComboBox::down-arrow {{ image: url("{arrow}"); width: 12px; height: 12px; }}')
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
        for widget in (self.part, self.used, self.editor_title, self.choice, self.hint, self.choice_save, self.value):
            detail.addWidget(widget)
        detail.setAlignment(self.choice_save, Qt.AlignmentFlag.AlignLeft)
        detail.addLayout(actions)
        self.editors = (self.used, self.editor_title, self.choice, self.hint, self.choice_save, self.value,
                        self.browse, self.save_button, self.reset)

    def _add_key_editor(self, detail: QVBoxLayout):
        """Add the hidden field for an API key."""
        # Typed hidden, never shown back.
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

    # Loading

    def prepare(self):
        """Read the settings once in the background; opening the panel then shows them at once."""
        def ready(result):
            if not self.result:
                self.result = result
                self.fill()

        if not self.result:
            self.early.call("settings", lambda: self.session.execute(dict(action="settings")), ready, lambda _: None)

    def stop(self):
        """Stop reading before the window closes. Downloads keep going."""
        self.watch.stop()
        self.ahead.stop()
        self.early.close()

    def open(self):
        super().open()
        self.message.setText("Reading settings...")
        if not self.result:  # Opened before `prepare` finished; the empty editor would show meanwhile.
            self.side.hide()
            self.summary.setText("reading...")
        self.background.call("settings", lambda: self.session.execute(dict(action="settings")), self.loaded,
                             self.show_failure)
        self.list.setFocus()

    def show_failure(self, error: str):
        """Say why the settings could not be read."""
        self.side.show()
        self.summary.clear()
        self.message.setText(error)

    def loaded(self, result, message: str = ""):
        chosen = result.get("saved") or self.selected_id()
        self.result = result
        self.side.show()
        if result.get("saved"):
            self.message.setText(f"Saved {self._label(result['saved'])}.")
        elif result.get("saved_key"):
            self.message.setText("Saved. The agent checks saved keys on its next online request.")
        elif result.get("removed_key"):
            self.message.setText("Removed.")
        elif result.get("moved") is not None:
            self.message.setText(self._moved_text(result["moved"]))
        else:
            self.message.setText(message)
        broken = sum(feature["health"] == "attention" for feature in result.get("features") or [])
        self.summary.setText(f"{broken} to fix" if broken else "")
        self.fill(chosen)

    def _rows(self) -> dict[str, dict]:
        return {row["key"]: row for row in self.result.get("settings") or []}

    def _label(self, key: str) -> str:
        row = self._rows().get(key)
        return row["label"] if row else key

    # Sections

    def show_section(self, key: str):
        self.section = key
        self.fill()

    def fill(self, chosen: Optional[str] = None):
        chosen = chosen or self.selected_id()
        self.list.clear()
        if not self.result:
            return
        rows = self._rows()
        from clipflow.setup.settings import SECTIONS as PLACES

        def cards(group: str):
            for feature in self.result.get("features") or []:
                if feature.get("group", "local") == group:
                    self._feature_card(feature)

        if self.section == "models":
            cards("local")
        elif self.section == "services":
            cards("tool")
            cards("online")
            for row in self.result.get("keys") or []:
                self._key_card(row)
        elif self.section == "editing":
            for key in ("size", "fps", *(key for key, _ in PLACES["editing"])):
                self._row_card(rows[key])
        elif self.section == "general":
            for key, hidden in PLACES["storage"]:
                unset = key == "CLIPFLOW_DATA_DIR" and rows[key]["state"] == "builtin"
                if not hidden or unset or rows[key]["health"] == "attention":
                    self._row_card(rows[key])
            self._memory_card()
            self._agent_cards()
        ids = [self._id(self.list.item(i)) for i in range(self.list.count())]
        target = ids.index(chosen) if chosen and chosen in ids else next((i for i, key in enumerate(ids) if key), 0)
        if self.list.count():
            self.list.setCurrentRow(target)
        self.show_item()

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
        elif feature.get("removal") and feature["removal"]["size"]:
            word = f"{amount(feature['removal']['size'])} \u00b7 ready"
        download = self.downloads.get(feature.get("profile") or "")
        if download:
            color, word, action = AMBER, _percent(download), None
            line = "downloading" + (f", {_size(download)}" if download.get("total") else "...")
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
        data = dict(key=key, label=title, kind="system", health=health, note=note, purpose=purpose, fix=fix)
        self._card(data, title, line, color, word or default)

    def _memory_card(self):
        """Show how many rules are saved and whether the agent gets them."""
        row, memory = self._rows()["CLIPFLOW_MEMORY"], self.result["memory"]
        on = bool(memory["file"]) and row["state"] == "ready"
        count = memory["error"] or f"{len(memory['rules'])} of {memory['limit']} rules"
        line = "needs the Global folder" if not memory["file"] else count if on else f"off \u00b7 {count}"
        color = RED if memory["error"] else DIM if not on else AMBER if memory["warning"] else GREEN
        self._card(dict(row, kind="memory", on=on, memory=memory), row["label"], line, color, "off",
                   "Open" if memory["file"] else None)

    def _agent_cards(self):
        agent = self.result.get("agent") or {}
        if agent.get("connected") and agent.get("values"):
            labels = ", ".join(self._label(key) for key in agent["values"])
            self._system_card("system:codex", "Codex", "has its own copy of some settings", "attention",
                              "Move here", f"Codex has its own {labels}. Move here so you both use the same.",
                              "Codex edits your video and reads your notes from here.",
                              fix=dict(label="Move here", move=True))
        elif agent.get("connected"):
            self._system_card("system:codex", "Codex", "ready to edit", "ready", "connected",
                              "",
                              "Codex edits your video and reads your notes from here.")
        else:
            self._system_card("system:codex", "Codex", "not connected", "optional", None,
                              "Add clipflow-mcp to Codex. The README has the command.",
                              "Codex edits your video and reads your notes from here.")

    # Detail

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
        self.change.hide()
        self.toggle.hide()
        for widget in self.removal_widgets:
            widget.hide()
        if not data:
            for widget in (self.name, self.state, self.note, self.purpose, self.source):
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
        elif data["kind"] == "memory":
            self._show_memory(data)
        else:
            self._show_row(data)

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
            self.note.setText(f"{row['key']} is set in the system, so that one is used.")
        elif row["where"] == "file":
            self.note.setText("Kept in a file only you can read.")
        else:
            self.note.setText(f"Keys are kept in {store}.")
        self.secret.clear()
        self.secret_remove.setVisible(row["where"] in ("keyring", "file"))
        self.source.setText("")

    def _show_memory(self, row: dict):
        """List the saved rules with the buttons that open their file and turn memory on or off."""
        memory = row["memory"]
        self.art.hide()
        self._no_editor()
        self.name.setText(row["label"])
        self.state.setStyleSheet(f"color: {GREEN if row['on'] else DIM};")
        self.state.setText("On" if row["on"] else "Off")
        self.note.setText(memory["error"] or memory["warning"] or row["purpose"] if memory["file"] else "Choose the Global folder first.")
        self.action.setText("Open file")
        self.action.setVisible(bool(memory["file"]))
        self.toggle.setText("Turn off" if row["on"] else "Turn on")
        self.toggle.setVisible(bool(memory["file"]) and not row["environment"])
        rules = [f"\u2022 {rule}" for rule in memory["rules"][:SHOWN_RULES]]
        if (hidden := len(memory["rules"]) - SHOWN_RULES) > 0:
            rules.append(f"and {hidden} more in the file")
        self.purpose.setText("\n".join(rules))
        if row["environment"]:
            self.source.setText(f"{row['key']} is set in the system, so that one is used.")

    def open_memory(self):
        """Open the rules in a text editor."""
        def show(result):
            opened = open_text(result["path"])
            self.message.setText("Save the file to change the rules. The agent reads them in its next session."
                                 if opened else f"Open it yourself: {result['path']}")
        self.background.call("settings", lambda: self.session.execute(dict(action="memory_file")), show,
                             self.message.setText)

    def toggle_memory(self):
        data = self.item()
        if not data or data["kind"] != "memory":
            return
        request = dict(action="setting", key=data["key"], value="0" if data["on"] else "")
        text = f"Agent Memory is {'off' if data['on'] else 'on'}."
        self.background.call("settings", lambda: self.session.execute(request),
                             lambda result: self.loaded(dict(result, saved=None), text), self.message.setText)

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
        if feature["state"] == "ready" and not self._fix(parts):
            self._no_editor()  # It works, so where its files are is a detail.
            self.change.setVisible(feature["group"] == "tool" and bool(parts))  # Models have a known place.
            self.remove_button.setVisible(bool(feature.get("removal")))
        else:
            self.show_location()

    def change_location(self):
        """Show the folder of the chosen tool, ready to type another one."""
        self.show_location()
        self.value.setFocus()

    def show_location(self):
        """Open the path editor of the selected feature."""
        self.change.hide()
        self.remove_button.hide()
        self.part.setVisible(self.part.count() > 1)
        self._edit_part()

    def ask_removal(self):
        """Say what removing the selected model means before anything is deleted."""
        feature = self.item()
        found = feature and feature.get("removal")
        if not found:
            return
        where = "\n".join(found["folders"])
        if found["kind"] == "forget":
            text = f"This is your folder, so the files stay. ClipFlow just stops using it.\n{where}"
            if feature["model"] in ("rife", "film"):
                text += "\nRIFE and FILM share it."
            self.confirm.setText("Stop using it")
        else:
            text = f"{found['impact']} You can download it again.\n{where}"
            if found["shared"]:
                text += "\nOther programs may use this copy too."
            self.confirm.setText(f"Remove {amount(found['size'])}")
        self.warning.setText(text)
        self.change.hide()
        self.remove_button.hide()
        for widget in (self.warning, self.confirm, self.keep):
            widget.show()
        self.keep.setFocus()

    def remove_model(self):
        feature = self.item()
        if not feature or not feature.get("removal"):
            return
        self.confirm.setEnabled(False)  # One click, one removal.
        self.message.setText("Removing...")
        request = dict(action="remove_model", model=feature["model"])
        self.background.call("settings", lambda: self.session.execute(request), self._removed, self._not_removed)

    def _removed(self, result):
        self.confirm.setEnabled(True)
        done = result["removed_model"]
        self.loaded(result, "ClipFlow no longer uses that folder." if done["kind"] == "forget" else
                    f"Removed {self._feature_label(result['model'])}. {amount(done['size'])} freed.")

    def _not_removed(self, error):
        self.confirm.setEnabled(True)
        self.message.setText(error)

    @staticmethod
    def _fix(parts: list[dict]) -> Optional[dict]:
        return next((part["fix"] for part in parts if part.get("fix")), None)

    def _edit_part(self):
        key = self.part.currentData()
        row = self._rows().get(key) if key else None
        if row:
            self._editor(row)
        else:  # FFmpeg, MiniLM and Openverse have nothing to type in.
            self._no_editor()

    def _no_editor(self):
        self.editing = None
        for widget in self.editors:
            widget.hide()
        self.source.setText("")

    def _show_row(self, row: dict):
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
            self._no_editor()
            return
        if row["kind"] == "choice":
            self._show_choice(row)
            return
        self._editor(row)

    def _show_choice(self, row: dict):
        """Offer the allowed values of one editing default."""
        self._no_editor()
        self.editing = row
        self.art.hide()
        self.state.setStyleSheet(f"color: {GREEN if row['chosen'] else DIM};")
        self.state.setText("Your choice" if row["chosen"] else "Default")
        self.note.setText(row["note"] or "For new edits. What you ask in the chat wins.")
        self.choice.clear()
        for value, title in row["options"]:
            self.choice.addItem(title, value)
        index = self.choice.findData(row["chosen"])
        self.choice.setEditable(False)  # A fresh field each time, so Enter is connected once.
        self.choice.setEditable(bool(row["hint"]))
        if self.choice.isEditable():
            self.choice.setCompleter(None)  # Completing "2" to "24" would save a value nobody typed.
            self.choice.lineEdit().setFont(self.value.font())
            self.choice.lineEdit().returnPressed.connect(self.save_choice)
        self.choice.setCurrentIndex(index)
        if index < 0:
            self.choice.setEditText(row["used"])
        self.hint.setText(row["hint"])
        for widget in (self.hint, self.choice_save):
            widget.setVisible(bool(row["hint"]) and not row["environment"])
        self.choice.setEnabled(not row["environment"])
        self.choice.show()
        if row["environment"]:
            self.source.setText(f"{row['key']} is set in the system, so that one is used.")

    def _editor(self, row: dict):
        """Point the editor at one setting."""
        self.editing = row
        used = row.get("used") or ""
        # The field below already shows a saved path; repeat it only when another one is in use.
        self.used.setVisible(bool(used) and not same_path(used, row.get("value") or ""))
        self.used.setToolTip(used)
        self.used.setText(f"Uses {used}" + (f"  ({row['source']})" if row.get("source") else ""))
        for widget in (self.choice, self.hint, self.choice_save):
            widget.hide()
        self.editor_title.show()
        for widget in (self.value, self.browse, self.save_button, self.reset):
            widget.show()
        self.value.setText(row.get("value") or "")
        self.value.setPlaceholderText(used or "not set")
        wins = row.get("environment") and row.get("value") and not same_path(row["environment"], row["value"])
        self.source.setText(f"The system sets {row['environment']}, so that one is used."
                            if wins else "")

    # Actions

    def download(self, profile: str):
        """Start a model download in its own process; it keeps going if this panel or the player closes."""
        from clipflow.setup import downloads as download_status

        if (download_status.read(profile) or {}).get("state") == "running":
            self.message.setText("This model is already downloading.")
            return
        python = Path(sys.executable)
        quiet = python.with_name("pythonw.exe")  # No console window on Windows.
        program = quiet if sys.platform == "win32" and quiet.is_file() else python
        started, _ = QProcess.startDetached(str(program), ["-m", "clipflow.setup.models", profile])
        if not started:
            self.message.setText("Could not start the download.")
            return
        self.downloads[profile] = dict(profile=profile, state="running", done=0, total=0, since=time.time())
        self.message.setText("Downloading. You can close this panel or the player; the download keeps going.")
        self.fill()

    def check_downloads(self):
        """Read the download status files: show progress, and report and forget finished downloads."""
        from clipflow.setup import downloads as download_status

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
            if profile in (feature.get("profile"), feature.get("model"), feature["id"]):
                return feature["label"]
        return profile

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
            self.secret.setFocus()
            return
        if data["kind"] == "memory":
            self.open_memory()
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
        if not row or row["kind"] == "system":
            return
        start = self.value.text() or row.get("used") or ""
        if row["kind"] == "dir":
            chosen = QFileDialog.getExistingDirectory(self, row["label"], start)
        else:
            chosen = QFileDialog.getOpenFileName(self, row["label"], start)[0]
        if chosen:
            self.value.setText(chosen)
            self.save(chosen)

    def save_choice(self):
        """Save the picked suggestion or the typed value."""
        text = self.choice.currentText()
        index = self.choice.findText(text)
        self.save(self.choice.itemData(index) if index >= 0 else text)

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
        if result.get("format"):
            self.formatted(result["format"])
        if saved:
            self.message.setText(f"Saved {self._label(saved)}.")
        if chosen:
            self.fill(chosen)
