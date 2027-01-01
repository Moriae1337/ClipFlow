"""The dialog that shows what deleting an edit removes, and asks for it."""

import sys
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLayout, QPlainTextEdit, QVBoxLayout, QWidget

from clipflow.live.window.ui.style import AMBER, GREEN, RED, SOFT, TEXT
from clipflow.live.window.ui.widgets import amount, button, count, label

if TYPE_CHECKING:
    from clipflow.live.window.panels.projects import ProjectsPanel


class DeletionReview(QDialog):
    """Keep the confirmation tied to the edit and paths the user reviewed."""

    def __init__(self, panel: "ProjectsPanel") -> None:
        super().__init__(panel)
        self.panel = panel
        self.removing = False
        self.setWindowTitle("Review project deletion")
        self.setStyleSheet("QDialog { background: palette(window); } QPlainTextEdit { background: palette(alternate-base); border: none; }")
        self.setFixedWidth(540)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        self.title = label("", TEXT, 17, wrap=True)
        self.summary = label("", GREEN, wrap=True)
        self.toggle = button("Show files", SOFT)
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self._expand)
        self.details = QWidget()
        details = QVBoxLayout(self.details)
        details.setContentsMargins(0, 0, 0, 0)
        self.details.hide()
        self.paths = QPlainTextEdit()
        self.paths.setFixedHeight(180)
        self.paths.setReadOnly(True)
        self.paths.setTabChangesFocus(True)
        self.warning = label("", AMBER, wrap=True)
        self.warning.setMinimumHeight(3 * self.warning.fontMetrics().lineSpacing())
        self.check = button("Check for additional folders", SOFT)
        self.retry_extra = False
        self.check.clicked.connect(lambda: self.scan(self.retry_extra))
        self.include = QCheckBox()
        self.include.toggled.connect(self.describe)
        for caption in (self.title, self.summary, self.warning):
            caption.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(caption)
        layout.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignLeft)
        for widget in (self.paths, self.check, self.include):
            details.addWidget(widget)
        layout.addWidget(self.details)
        actions = QHBoxLayout()
        self.keep = button("Cancel")
        self.keep.clicked.connect(self.reject)
        self.confirm = button("Delete project", RED)
        self.confirm.clicked.connect(self.remove)
        actions.addStretch()
        actions.addWidget(self.keep)
        actions.addWidget(self.confirm)
        layout.addLayout(actions)
        for control in (self.keep, self.confirm, self.check, self.toggle):
            control.setAutoDefault(False)

    def _expand(self, expanded: bool) -> None:
        if not expanded:
            self.include.setChecked(False)
        self.details.setVisible(expanded)
        self.toggle.setText("Hide files" if expanded else "Show files")
        self._fit_height()

    def _fit_height(self) -> None:
        # Release the expanded minimum height before shrinking the dialog.
        layout = cast(QLayout, self.layout())
        layout.activate()
        self.resize(self.width(), layout.totalHeightForWidth(self.width()))

    def start(self, row: dict) -> None:
        """Ask about deleting the selected edit."""
        self.row = row
        action = "Close and delete" if row["current"] else "Delete"
        self.title.setText(f'{action} "{row["name"]}"?')
        self.include.blockSignals(True)
        self.include.setChecked(False)
        self.include.blockSignals(False)
        self.toggle.setChecked(False)
        self.include.hide()
        self.check.hide()
        self.warning.clear()
        self.check.setText("Check for additional folders")
        self._fit_height()
        self.open()
        self.keep.setFocus()
        self.scan(False)

    def scan(self, extra: bool) -> None:
        """List what would be deleted; `extra` also looks for other folders."""
        self.confirm.setEnabled(False)
        self.check.hide()
        self.summary.setText("Checking for additional folders..." if extra else "Checking project files...")
        if not extra:
            self.paths.clear()
            self.warning.clear()
        request = dict(action="project_files", path=self.row["live"], session=self.row["session"], files=extra)

        def ready(result):
            if result["current"] != self.row["current"]:
                self.reject()
                self.panel.status.setText("The open project changed. Reopen Projects and review it again.")
                return
            self.plan = result
            self.retry_extra = True
            if result["folders"]:
                self.include.setText("Include the entire folder and all its contents" if result["whole"]
                                     else "Include the listed working folders and their contents")
                self.include.show()
            elif extra:
                self.check.setText("No additional folders found")
                self.check.setEnabled(False)
                self.check.show()
            else:
                self.check.setEnabled(True)
                self.check.show()
            self.describe()

        def failed(message):
            if extra:
                self.describe()
                self.warning.setText(f"{self.warning.text()}\nCould not check additional folders. {message}")
            else:
                self.summary.setText("Could not check project files")
                self.warning.setText(message)
            self.check.setEnabled(True)
            self.check.setText("Retry check")
            self.check.show()
            self.toggle.setChecked(True)
            self._fit_height()

        self.retry_extra = extra
        self.panel.background.call("project_files", lambda: self.panel.session.execute(request), ready, failed)

    def describe(self) -> None:
        """List the videos, folders and records that would go."""
        plan = self.plan
        include = self.include.isChecked()
        whole = include and plan["whole"]
        place = "Recycle Bin" if sys.platform == "win32" else "Trash"
        size = plan["extra"] if whole else plan["size"] + (plan["extra"] if include else 0)
        versions = count(len(plan["videos"]), "version")
        self.summary.setText(f"{'Entire folder' if whole else versions}  ·  {amount(size)}")
        lines = []
        if not whole:
            lines.extend([versions, *plan["videos"]])
            if plan["metadata"]:
                lines.extend(["", "Version metadata", *plan["metadata"]])
        if plan["folders"]:
            heading = "Entire folder" if plan["whole"] else "Working folders"
            lines.extend(["", heading + (" (included)" if include else " (kept)"), *plan["folders"]])
        self.paths.setPlainText("\n".join(lines).strip())
        scope = "Versions and working folders" if include else "Versions"
        self.warning.setText(
            f"The entire folder will move to the {place}, including source footage, exports, notes and history."
            if whole else
            f"{scope} will move to the {place}.\n"
            "Notes and history will be permanently deleted.\n"
            "Original files and exports will stay."
        )
        self.confirm.setText("Move entire folder to " + place if whole else
                             "Delete project and working folders" if include else "Delete project")
        self.confirm.setEnabled(True)
        self._fit_height()

    def remove(self) -> None:
        """Delete what was listed."""
        row = self.row
        files = self.include.isChecked()
        self.panel.status.setText(f"Deleting {row['name']}...")
        expected = self.plan if files else dict(self.plan, folders=[], whole=None, extra=0)
        if not row["current"]:
            self.accept()
            self.panel._change("delete_project", row, files=files, expected=expected)
            return

        self.removing = True
        self.setEnabled(False)
        self.summary.setText("Closing video and deleting project...")
        request = dict(action="delete_project", path=row["live"], session=row["session"], files=files, expected=expected)

        def finished(result):
            self.removing = False
            self.setEnabled(True)
            self.accept()
            if isinstance(result, str):
                self.panel.status.setText(result)
            else:
                self.panel.loaded(result)
            self.panel.filter.setFocus()

        self.panel.delete_current(request, finished)

    def reject(self) -> None:
        """Close the question unless files are being deleted."""
        if not self.removing:
            super().reject()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.reject()
        else:
            super().keyPressEvent(event)
