"""The right column of the settings panel: the selected card, its next step and its editors."""

from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from clipflow.live.window.widgets import (
    AMBER,
    CARD,
    DIM,
    GREEN,
    RED,
    SOFT,
    TEXT,
    amount,
    button,
    illustration,
    label,
    same_path,
)

HEALTH = dict(ready=(GREEN, "ready"), attention=(RED, "fix"), optional=(DIM, "optional"))
# The state of a feature, its colour and the word or button its card shows.
STATES = dict(ready=(GREEN, "ready", None), download=(AMBER, "", "Download"), install=(DIM, "", "How to install"),
              attention=(RED, "", "Fix"), setup=(DIM, "", "Set up"))
STATE_TEXT = dict(ready="Ready", download="Model not downloaded", install="Needs a Python package",
                  attention="Needs attention", setup="Not set up")
SHOWN_RULES = 8  # More would push the buttons below out of the panel; the file has them all.


def found_fix(parts: list[dict]) -> Optional[dict]:
    return next((part["fix"] for part in parts if part.get("fix")), None)


def key_line(row: dict) -> str:
    tail = f" \u2026{row['tail']}" if row["tail"] else ""
    if row["environment"]:
        return f"set in the environment{tail}"
    if row["where"] == "keyring":
        return f"saved{tail}"
    if row["where"] == "file":
        return f"saved in a file{tail}"
    return "no key"


class SettingDetail(QWidget):
    """Show the selected card and the fields that change it; the panel carries out what they ask for.

    Attributes:
        editing: The setting row the editor changes.
    """

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.editing: Optional[dict] = None
        self.setMinimumWidth(320)  # A long path must not squeeze the list; both columns keep their share.
        detail = QVBoxLayout(self)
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

    def _build_heading(self) -> QHBoxLayout:
        """Make the picture, name and state of the selected card."""
        top = QHBoxLayout()
        self.art = QLabel()
        self.art.setFixedSize(132, 66)
        self.art.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.art.setStyleSheet(f"background: {CARD};")
        heading = QVBoxLayout()
        self.name = label("", TEXT, 15, wrap=True)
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
        self.action.clicked.connect(self.panel.act)
        action_row = QHBoxLayout()
        action_row.addWidget(self.action)
        self.toggle = button("")
        self.toggle.clicked.connect(self.panel.toggle_memory)
        action_row.addWidget(self.toggle)
        self.test = button("Test connection")
        self.test.clicked.connect(self.panel.test_connection)
        action_row.addWidget(self.test)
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
        self.confirm.clicked.connect(self.panel.remove_model)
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
        self.value.returnPressed.connect(lambda: self.panel.save(self.value.text()))
        # Editing defaults are picked from a list and saved at once; some also take a typed value.
        self.choice = QComboBox()
        self.choice.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.choice.activated.connect(lambda _: self.panel.save_choice())
        self.hint = label("", DIM, 11, wrap=True)
        self.choice_save = button("save", GREEN)
        self.choice_save.clicked.connect(self.panel.save_choice)
        arrow = Path(__file__).with_name("arrow.svg").as_posix()
        for box in (self.part, self.choice):  # The arrow says there is a list, also beside a typed value.
            box.setStyleSheet(f'QComboBox::drop-down {{ border: none; width: 26px; }}'
                              f' QComboBox::down-arrow {{ image: url("{arrow}"); width: 12px; height: 12px; }}')
        actions = QHBoxLayout()
        self.browse = button("browse")
        self.browse.clicked.connect(self.panel.find)
        self.save_button = button("save", GREEN)
        self.save_button.clicked.connect(lambda: self.panel.save(self.value.text()))
        self.reset = button("use default")
        self.reset.clicked.connect(lambda: self.panel.save(""))
        widget: QWidget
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
        self.secret.returnPressed.connect(self.panel.save_key)
        key_actions = QHBoxLayout()
        self.secret_save = button("save", GREEN)
        self.secret_save.clicked.connect(self.panel.save_key)
        self.secret_remove = button("remove")
        self.secret_remove.clicked.connect(lambda: self.panel.save_key(remove=True))
        key_actions.addWidget(self.secret_save)
        key_actions.addWidget(self.secret_remove)
        key_actions.addStretch(1)
        detail.addWidget(self.secret)
        detail.addLayout(key_actions)
        self.key_widgets = (self.secret, self.secret_save, self.secret_remove)

    def show_item(self):
        data = self.panel.item()
        self.editing = None
        self.part.blockSignals(True)
        self.part.clear()
        self.part.blockSignals(False)
        self.part.hide()
        self.change.hide()
        self.toggle.hide()
        self.test.setVisible(bool(data and (data.get("id") == "openverse" or
                                            data["kind"] == "api_key" and (data["environment"] or data["where"]))))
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
        elif data["kind"] == "graphics_trust":
            self._show_graphics_trust(data)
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
        self.state.setText(key_line(row).capitalize())
        self.purpose.setText(row["purpose"] + ("" if saved else " Paste your API key below and save it."))
        store = self.panel.result.get("key_store") or ""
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
        self.note.setText(memory["error"] or memory["warning"] or row["purpose"] if memory["file"]
                          else "Choose the Global folder first.")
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

    def _show_graphics_trust(self, row: dict):
        self.art.hide()
        self._no_editor()
        self.name.setText(row["label"])
        self.state.setStyleSheet(f"color: {GREEN if row['on'] else DIM};")
        self.state.setText("On for all projects" if row["on"] else "Off")
        self.note.setText("Let the agent run Blender and HyperFrames scripts without asking in any project.")
        self.action.setText("Revoke trust…" if row["on"] else "Allow for all projects…")
        self.action.show()
        self.purpose.setText("Scripts run with your permissions and can access files and the network.")

    def _show_feature(self, feature: dict):
        rows = self.panel.rows()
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
                               bool(feature.get("profile") or found_fix(parts)))
        self.action.setText("Download" if feature.get("profile") else (found_fix(parts) or {}).get("label", ""))
        purpose = " ".join(dict.fromkeys(part["purpose"] for part in parts)) or feature.get("purpose", "")
        if feature["state"] == "download":
            self.note.setText("Click Download to use this model on your computer.")
        self.purpose.setText(purpose)
        self.part.blockSignals(True)
        for part in parts:
            self.part.addItem(part["label"], part["key"])
        first = next((i for i, part in enumerate(parts) if part["health"] != "ready"), 0)
        self.part.setCurrentIndex(first)
        self.part.blockSignals(False)
        if feature["state"] == "ready" and not found_fix(parts):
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
        feature = self.panel.item()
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

    def _edit_part(self):
        key = self.part.currentData()
        row = self.panel.rows().get(key) if key else None
        if row:
            self._edit_row(row)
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
        self.state.setText(row.get("status_text") or {"ready": "Ready", "attention": "Needs attention", "optional": "Optional, off"}[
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
        self._edit_row(row)

    def _show_choice(self, row: dict):
        """Offer the allowed values of one editing default."""
        self._no_editor()
        self.editing = row
        self.art.hide()
        self.state.setStyleSheet(f"color: {GREEN if row['chosen'] else DIM};")
        self.state.setText("Your choice" if row["chosen"] else "Default")
        self.note.setText(row["note"] or "")
        self.choice.clear()
        for value, title in row["options"]:
            self.choice.addItem(title, value)
        index = self.choice.findData(row["chosen"])
        self.choice.setEditable(False)  # A fresh field each time, so Enter is connected once.
        self.choice.setEditable(bool(row["hint"]))
        if self.choice.isEditable():
            # Completing "2" to "24" would save a value nobody typed.
            self.choice.setCompleter(None)  # type: ignore[arg-type]
            field: Any = self.choice.lineEdit()
            field.setFont(self.value.font())
            field.returnPressed.connect(self.panel.save_choice)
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

    def _edit_row(self, row: dict):
        """Point the editor at one setting."""
        self.editing = row
        used = row.get("used") or ""
        # The field below already shows a saved path; repeat it only when another one is in use.
        self.used.setVisible(bool(used) and not same_path(used, row.get("value") or ""))
        self.used.setToolTip(used)
        self.used.setText(f"Uses {used}" + (f"  ({row['source']})" if row.get("source") else ""))
        widget: QWidget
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
