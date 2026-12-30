"""The panel that lists every key."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from clipflow.live.window.style import CARD, DIM, SOFT, TEXT
from clipflow.live.window.widgets import Panel, label


class HelpPanel(Panel):
    """Keys grouped by task, as cards in two columns."""

    def __init__(self, parent: QWidget, groups: tuple, note: str):
        super().__init__("help", parent)
        self.header.addStretch(1)
        self.header.addWidget(label("F1 or Esc closes", DIM, 11))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        columns = QHBoxLayout(body)
        columns.setContentsMargins(0, 8, 0, 0)
        columns.setSpacing(12)
        sides = [QVBoxLayout(), QVBoxLayout()]
        for side in sides:
            side.setSpacing(12)
            columns.addLayout(side, 1)
        heights = [0, 0]
        for title, accent, rows in groups:
            card = QFrame()
            card.setObjectName("card")
            card.setStyleSheet(f"QFrame#card {{ background: {CARD}; border-left: 3px solid {accent}; }}"
                               f"QLabel {{ color: {SOFT}; font-size: 12px; }} QLabel#key {{ color: {TEXT}; }}")
            lines = QGridLayout(card)
            lines.setContentsMargins(14, 10, 14, 12)
            lines.setSpacing(6)
            lines.setColumnMinimumWidth(0, 128)
            lines.setColumnStretch(1, 1)
            lines.addWidget(label(title, accent, 11), 0, 0, 1, 2)
            for row, (keys, text) in enumerate(rows, 1):
                chip = QLabel(keys)
                chip.setObjectName("key")
                action = QLabel(text)
                action.setWordWrap(True)
                action.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                lines.addWidget(chip, row, 0, Qt.AlignmentFlag.AlignTop)
                lines.addWidget(action, row, 1)
            shortest = heights.index(min(heights))  # Balance the columns by row count.
            sides[shortest].addWidget(card)
            heights[shortest] += len(rows) + 2
        for side in sides:
            side.addStretch(1)
        scroll.setWidget(body)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        body.setStyleSheet("background: transparent;")
        self.layout_.addWidget(scroll, 1)
        footer = label(note, DIM, 11)
        footer.setWordWrap(True)
        self.layout_.addWidget(footer)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def open(self):
        super().open()
        self.setFocus()  # Esc reaches the panel, which has no text field to hold focus.
