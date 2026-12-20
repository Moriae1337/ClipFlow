"""Inspect a selected detail and export a separate upscaled copy."""

from pathlib import Path
from threading import Event
from uuid import uuid4

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
)
from shiboken6 import isValid

from clipflow.rendering.enhancement import compare_enhancement, enhance_video
from clipflow.rendering.enhancement_models import list_enhancement_models


class Detail(QLabel):
    """Choose a normalized crop center by clicking the source."""

    def mousePressEvent(self, event):
        self.point = (event.position().x() / self.width(), event.position().y() / self.height())
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap() and not self.pixmap().isNull():
            painter = QPainter(self)
            painter.setPen(Qt.GlobalColor.cyan)
            x, y = self.point
            w, h = self.span
            painter.drawRect(
                round(max(0, min(x * self.width() - w / 2, self.width() - w))),
                round(max(0, min(y * self.height() - h / 2, self.height() - h))),
                w - 1,
                h - 1,
            )
            painter.end()


class UpscaleDialog(QDialog):
    """Run previews and exports off the playback thread."""

    progress = Signal(int, int)

    def __init__(self, parent, source, seconds):
        super().__init__(parent)
        self.setWindowTitle("Video enhancement")
        self.setObjectName("root")
        self.setStyleSheet("""
            QDialog {background: #0c0d0f; color: #e1e6e7;}
            QLabel {color: #d6dddd;}
            QPushButton {background: #20282b; color: #eff4f5; padding: 8px 12px; border-radius: 4px;}
            QPushButton:hover {background: #30463c;}
            QPushButton:disabled {color: #748084;}
            QPushButton#export {background: #a1e9bd; color: #101912;}
            QPushButton#export:disabled {background: #34433a; color: #95afa0;}
        """)
        self.source = Path(source)
        self.seconds = seconds
        self.background = parent.background
        self.folder = Path(parent.session.tmp)
        self.models = list_enhancement_models()
        self.cancel = Event()
        self.busy = False
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(
            QLabel(
                f"{self.source.name}    /    {seconds:.2f} s     •     Click the frame to choose a detail."
            )
        )
        row = QHBoxLayout()
        layout.addLayout(row)
        self.detail = Detail("Loading frame…")
        self.detail.point = (0.5, 0.5)
        row.addWidget(self.detail)
        self.preview = QLabel("Compare a 1 s detail here.\nOpen the clip to inspect motion.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedSize(360, 222)
        row.addWidget(self.preview)
        self.split = QSlider(Qt.Orientation.Horizontal)
        self.split.setRange(0, 100)
        self.split.setValue(50)
        self.split.setToolTip("Drag to compare Lanczos on the left and the selected model on the right")
        self.split.valueChanged.connect(self.wipe)
        layout.addWidget(self.split)
        self.split.hide()
        self.model = QComboBox()
        for entry in self.models:
            status = "" if entry["installed"] else f"   /   {entry['bytes'] / 1e6:.1f} MB download"
            self.model.addItem(entry["name"] + status, entry["id"])
        self.model.setCurrentIndex(1)
        self.scale = QComboBox()
        self.scale.setMinimumContentsLength(18)
        self.scale.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for s in (2, 3, 4):
            self.scale.addItem(f"{s}×", s)
        self.device = QComboBox()
        self.device.addItems(["auto", "cuda", "cpu"])
        options = QHBoxLayout()
        layout.addLayout(options)
        for label, widget in [("Model", self.model), ("Scale", self.scale), ("Device", self.device)]:
            options.addWidget(QLabel(label))
            options.addWidget(widget)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        strength = QHBoxLayout()
        layout.addLayout(strength)
        self.mix = QSlider(Qt.Orientation.Horizontal)
        self.mix.setRange(0, 100)
        self.mix.setValue(65)
        self.percent = QLabel()
        strength.addWidget(self.percent)
        strength.addWidget(self.mix)
        self.mix.valueChanged.connect(self.describe)
        self.model.currentIndexChanged.connect(self.describe)
        self.describe()
        self.status = QLabel("The original stays unchanged. Exports include the source audio.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        layout.addWidget(self.bar)
        self.bar.hide()
        self.progress.connect(self.update_progress)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.buttons = []
        for label, fn in [
            ("Test selected", lambda: self.run("pair")),
            ("Compare all", lambda: self.run("all")),
            ("Open result", self.open_result),
            ("Export MP4…", lambda: self.run("export")),
            ("Cancel export", self.cancel.set),
        ]:
            button = QPushButton(label)
            button.clicked.connect(fn)
            actions.addWidget(button)
            self.buttons.append(button)
        self.buttons[2].setEnabled(False)
        self.buttons[3].setObjectName("export")
        self.buttons[-1].hide()
        self.background.call("upscale-frame", self.thumbnail, self.loaded, self.frame_error)

    def frame_error(self, message):
        if isValid(self) and self.isVisible():
            self.status.setText(message)

    def thumbnail(self):
        import cv2 as cv

        cap = cv.VideoCapture(str(self.source))
        try:
            cap.set(cv.CAP_PROP_POS_MSEC, self.seconds * 1000)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Frame unavailable. Try an earlier time.")
            h, w = frame.shape[:2]
            factor = min(330 / w, 210 / h)
            thumb = cv.resize(frame, (round(w * factor), round(h * factor)))
            return cv.imencode(".png", thumb)[1].tobytes(), w, h
        finally:
            cap.release()

    def loaded(self, result):
        if not isValid(self) or not self.isVisible():
            return
        data, w, h = result
        pic = QPixmap()
        pic.loadFromData(data)
        self.detail.setFixedSize(pic.size())
        self.detail.span = (round(min(1, 192 / w) * pic.width()), round(min(1, 128 / h) * pic.height()))
        self.detail.setPixmap(pic)
        for i in range(3):
            s = i + 2
            self.scale.setItemText(i, f"{s}×  {w * s} × {h * s}")
            self.scale.model().item(i).setEnabled(
                w * h * s * s <= 4096 * 2160 and max(w, h) * s <= 8192 and not (w * s % 2 or h * s % 2)
            )
        if not self.scale.model().item(0).isEnabled():
            self.buttons[3].setEnabled(False)
            self.status.setText("This source exceeds the export limit at 2×. Detail tests remain available.")

    def describe(self):
        item = self.models[self.model.currentIndex()]
        self.info.setText(
            item["description"] if item["runtime"] else "Install PyTorch for neural enhancement."
        )
        self.mix.setEnabled(item["id"] != "lanczos")
        self.percent.setText(f"Model strength    {self.mix.value() if self.mix.isEnabled() else 0}%")

    def run(self, mode):
        key = self.model.currentData()
        choices = [m["id"] for m in self.models] if mode == "all" else list(dict.fromkeys(["lanczos", key]))
        settings = dict(
            device=self.device.currentText(), scale=self.scale.currentData(), strength=self.mix.value() / 100
        )
        if settings["strength"]:
            missing = [m for m in list_enhancement_models() if m["id"] in choices and not m["installed"]]
            if missing:
                total = sum(m["bytes"] for m in missing) / 1e6
                if (
                    QMessageBox.question(
                        self,
                        "Download weights",
                        f"Download {total:.1f} MB from the model publishers? Only weights are transferred.",
                    )
                    != QMessageBox.StandardButton.Yes
                ):
                    return
                settings["download"] = True
        if mode == "export":
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export enhanced video",
                str(self.source.with_name(self.source.stem + "-" + key + ".mp4")),
                "MP4 (*.mp4)",
            )
            if not path:
                return

            def report(n, total):
                if self.cancel.is_set():
                    raise RuntimeError("Export cancelled.")
                self.progress.emit(n, total)

            def work():
                return enhance_video(self.source, path, dict(settings, model=key), report)
        else:
            x, y = self.detail.point
            path = self.folder / ("detail-" + uuid4().hex + ".mp4")

            def work():
                return compare_enhancement(
                    self.source, path, choices, seconds=self.seconds, x=x, y=y, **settings
                )

        self.busy = True
        self.cancel.clear()
        for widget in self.buttons[:-1] + [self.model, self.mix, self.device, self.scale, self.detail]:
            widget.setEnabled(False)
        self.buttons[-1].setVisible(mode == "export")
        self.bar.setRange(0, 0)
        self.bar.show()
        self.status.setText("Processing locally…")
        self.background.call("upscale", work, self.finished, self.reset_controls)

    def update_progress(self, n, total):
        self.bar.setRange(0, total)
        self.bar.setValue(n)

    def reset_controls(self, message):
        self.busy = False
        self.bar.hide()
        self.buttons[-1].hide()
        for widget in self.buttons[:-1] + [self.model, self.mix, self.device, self.scale, self.detail]:
            widget.setEnabled(True)
        self.buttons[2].setEnabled(hasattr(self, "result_path"))
        self.buttons[3].setEnabled(self.scale.model().item(self.scale.currentIndex()).isEnabled())
        self.describe()
        self.status.setText(message)

    def wipe(self):
        pic = self.right.copy()
        edge = round(pic.width() * self.split.value() / 100)
        painter = QPainter(pic)
        painter.setClipRect(0, 0, edge, pic.height())
        painter.drawPixmap(0, 0, self.left)
        painter.setClipping(False)
        painter.setPen(Qt.GlobalColor.cyan)
        painter.drawLine(edge, 0, edge, pic.height())
        painter.end()
        self.preview.setPixmap(pic)

    def finished(self, result):
        self.result_path = result["output"]
        self.reset_controls("Saved    " + self.result_path)
        if "still" in result:
            self.split.hide()
            if len(result["timings"]) == 2:
                grid = QPixmap(result["still"])
                width = grid.width() // 2
                self.left, self.right = [
                    grid.copy(x, 36, width, grid.height() - 36).scaled(
                        self.preview.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    for x in (0, width)
                ]
                self.split.show()
                self.wipe()
                self.status.setText(
                    "Drag the slider    /    Lanczos on the left    ·    "
                    + list(result["timings"])[1]
                    + " on the right"
                )
                return
            self.preview.setPixmap(
                QPixmap(result["still"]).scaled(
                    self.preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self.status.setText(
                "ms per crop   /   "
                + "  ·  ".join(f"{k} {v['ms_per_crop']:.0f} ms" for k, v in result["timings"].items())
            )

    def open_result(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.result_path))

    def reject(self):
        if not self.busy:
            super().reject()
