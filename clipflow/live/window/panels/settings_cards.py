"""The cards of the settings panel: one line per feature, key or setting, with its state and next step."""

from typing import Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QLabel, QListWidgetItem, QPushButton, QVBoxLayout

from clipflow.core import graphics_trust
from clipflow.live.window.panels.model_downloads import percent, size
from clipflow.live.window.widgets import AMBER, CARD, DIM, GREEN, RED, TEXT, amount, card, label

HEALTH = dict(ready=(GREEN, "ready"), attention=(RED, "fix"), optional=(DIM, "optional"))
# The state of a feature, its colour and the word or button its card shows.
STATES = dict(ready=(GREEN, "ready", None), download=(AMBER, "", "Download"), install=(DIM, "", "How to install"),
              attention=(RED, "", "Fix"), setup=(DIM, "", "Set up"))
# The short line a card shows; the full note is in the detail.
STATE_LINE = dict(download="model not downloaded", install="needs a Python package",
                  attention="not found where it should be")


def card_id(item: Optional[QListWidgetItem]) -> Optional[str]:
    data = item.data(Qt.ItemDataRole.UserRole) if item else None
    return (data.get("id") or data.get("key")) if data else None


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


class SettingsCards:
    """Fill the panel's list with the cards of the open section."""

    def __init__(self, panel):
        self.panel = panel

    def fill(self, chosen: Optional[str] = None):
        """List the cards of the open section and select `chosen`, or the card selected before."""
        chosen = chosen or self.panel.selected_id()
        self.panel.list.clear()
        if not self.panel.result:
            return
        rows = self.panel.rows()
        from clipflow.setup.settings import SECTIONS as PLACES

        def cards(group: str):
            for feature in self.panel.result.get("features") or []:
                if feature.get("group", "local") == group:
                    self._feature_card(feature)

        if self.panel.section == "models":
            cards("local")
        elif self.panel.section == "services":
            cards("tool")
            cards("online")
            for row in self.panel.result.get("keys") or []:
                self._key_card(row)
        elif self.panel.section == "editing":
            for key in ("size", "fps", *(key for key, _ in PLACES["editing"])):
                self._row_card(rows[key])
        elif self.panel.section == "general":
            for key, hidden in PLACES["storage"]:
                unset = key == "CLIPFLOW_DATA_DIR" and rows[key]["state"] == "builtin"
                if not hidden or unset or rows[key]["health"] == "attention":
                    self._row_card(rows[key])
            self._memory_card()
            self._graphics_trust_card()
            self._agent_cards()
        ids = [card_id(self.panel.list.item(i)) for i in range(self.panel.list.count())]
        target = ids.index(chosen) if chosen and chosen in ids else next((i for i, key in enumerate(ids) if key), 0)
        if self.panel.list.count():
            self.panel.list.setCurrentRow(target)
        self.panel.detail.show_item()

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
            press.clicked.connect(lambda: self.panel.act_on(item))
            layout.addWidget(press)
        else:
            layout.addWidget(label(word, color, 12))
        self.panel.list.addItem(item)
        self.panel.list.setItemWidget(item, frame)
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
        rows = self.panel.rows()
        if feature["state"] == "ready" and found_fix([rows[key] for key in feature["keys"] if key in rows]):
            color, word, action = AMBER, "agent only", "Move here"
        elif feature.get("removal") and feature["removal"]["size"]:
            word = f"{amount(feature['removal']['size'])} \u00b7 ready"
        download = self.panel.downloads.running.get(feature.get("profile") or "")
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
        data = dict(key=key, label=title, kind="system", health=health, note=note, purpose=purpose, fix=fix)
        self._card(data, title, line, color, word or default)

    def _memory_card(self):
        """Show how many rules are saved and whether the agent gets them."""
        row, memory = self.panel.rows()["CLIPFLOW_MEMORY"], self.panel.result["memory"]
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
        agent = self.panel.result.get("agent") or {}
        if agent.get("connected") and agent.get("values"):
            labels = ", ".join(self.panel.setting_label(key) for key in agent["values"])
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
        claude = bool((self.panel.result.get("claude") or {}).get("connected"))
        self._system_card("system:claude", "Claude Code", "ready to edit" if claude else "not connected",
                          "ready" if claude else "optional", "connected" if claude else None,
                          "" if claude else "Add clipflow-mcp to Claude Code. The README has the command.",
                          "Claude Code edits your video and reads your notes from here. It measures sound but cannot "
                          "hear it, so listen to the result yourself.")
