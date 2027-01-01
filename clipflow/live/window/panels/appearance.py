"""Appearance controls for the Live settings panel."""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QSignalBlocker, QSize, Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from clipflow.live.window.ui.icons import swatch
from clipflow.live.window.ui.style import (
    ACCENT,
    ARROW,
    DIM,
    MIN_BACKGROUND_OPACITY,
    MODES,
    SIZES,
    SOFT,
    TEXT,
    Appearance,
    Wallpaper,
    mono_fonts,
)
from clipflow.live.window.ui.widgets import JumpSlider, button, label

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow


class _Choice(QComboBox):
    """Fit the selected value inline and show full names in the popup."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setAccessibleName(title)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            "QComboBox { background: transparent; border: none; border-radius: 3px; padding: 4px 6px; }"
            "QComboBox:hover, QComboBox:focus { background: palette(base); }"
            f'QComboBox::down-arrow {{ image: url("{ARROW}"); width: 12px; height: 12px; }}'
        )
        self.currentTextChanged.connect(self.updateGeometry)

    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        size.setWidth(self.fontMetrics().horizontalAdvance(self.currentText()) + 36)
        return size

    def showPopup(self) -> None:
        self.view().setMinimumWidth(self.view().sizeHintForColumn(0) + 24)
        super().showPopup()


class AppearanceEditor(QScrollArea):
    """Apply preferences independently of model downloads and project settings."""

    def __init__(self, viewer: "LiveWindow") -> None:
        super().__init__()
        self.viewer = viewer
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.viewport().setAutoFillBackground(False)
        body = QWidget()
        self.setWidget(body)
        body.setAutoFillBackground(False)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 12, 0)
        form = QWidget()
        form.setMaximumWidth(560)
        grid = QGridLayout(form)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        self._type_and_color(grid)
        self.background, self.background_percent, _ = self._opacity_row(
            grid, 2, "Background opacity", minimum=MIN_BACKGROUND_OPACITY
        )
        self.background.valueChanged.connect(lambda value: self._change(background_opacity=value))
        self._wallpaper(grid)
        self.reset = button("Reset appearance", DIM)
        self.reset.clicked.connect(lambda: self._apply(Appearance(), QPixmap()))
        grid.addWidget(self.reset, 5, 1, Qt.AlignmentFlag.AlignLeft)
        self.message = label("", SOFT, wrap=True)
        grid.addWidget(self.message, 6, 1)
        layout.addWidget(form)
        layout.addStretch(1)
        self.sync()

    def _type_and_color(self, grid: QGridLayout) -> None:
        grid.addWidget(label("Accent", SOFT), 0, 0)
        self.accent = button("")
        self.accent.setIconSize(QSize(20, 20))
        self.accent.setToolTip("Choose accent color")
        self.accent.clicked.connect(self._pick_color)
        grid.addWidget(self.accent, 0, 1, Qt.AlignmentFlag.AlignLeft)
        self.fonts = _Choice("Interface font")
        self.fonts.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.fonts.setMinimumContentsLength(6)
        self.fonts.addItem("Default mono", "")
        for name in mono_fonts():
            self.fonts.addItem(name, name)
        self.fonts.activated.connect(lambda _: self._change(font=self.fonts.currentData()))
        self.sizes = _Choice("Text size")
        for size in SIZES:
            self.sizes.addItem(f"{size} px", size)
        self.sizes.activated.connect(lambda _: self._change(size=self.sizes.currentData()))
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.fonts)
        row.addWidget(self.sizes)
        row.addStretch(1)
        grid.addWidget(label("Font", SOFT), 1, 0)
        grid.addLayout(row, 1, 1)

    def _wallpaper(self, grid: QGridLayout) -> None:
        grid.addWidget(label("Wallpaper", SOFT), 3, 0)
        self.choose = button("Choose image…", ACCENT)
        self.choose.clicked.connect(self._pick_image)
        self.remove = button("Remove", DIM)
        self.remove.clicked.connect(lambda: self._apply(replace(self.look, wallpaper=""), QPixmap()))
        self.filename = label("", SOFT)
        self.filename.setTextFormat(Qt.TextFormat.PlainText)
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self.choose)
        row.addWidget(self.filename, 1)
        row.addWidget(self.remove)
        self.mode = _Choice("Wallpaper layout")
        self.mode.addItems(MODES)
        self.mode.activated.connect(lambda _: self._change(mode=self.mode.currentText()))
        row.addWidget(self.mode)
        grid.addLayout(row, 3, 1)
        self.opacity, self.percent, self.opacity_label = self._opacity_row(grid, 4, "Wallpaper opacity")
        self.opacity.valueChanged.connect(lambda value: self._change(opacity=value))

    def _opacity_row(self, grid: QGridLayout, index: int, title: str, *,
                     minimum: int = 0) -> tuple[JumpSlider, QLabel, QLabel]:
        caption = label(title, SOFT)
        slider = JumpSlider()
        slider.setMinimumHeight(22)
        slider.setStyleSheet("QSlider::groove:horizontal { background: #70777F; }")
        slider.setAccessibleName(title)
        slider.setRange(minimum, 100)
        slider.setTracking(False)
        percent = label("", TEXT)
        percent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider.sliderMoved.connect(lambda value: percent.setText(f"{value}%"))
        slider.sliderMoved.connect(self._preview_opacity)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(slider, 1)
        row.addWidget(percent)
        grid.addWidget(caption, index, 0)
        grid.addLayout(row, index, 1)
        return slider, percent, caption

    def _preview_opacity(self) -> None:
        self.viewer.preview_opacity(self.opacity.sliderPosition(), self.background.sliderPosition())

    @property
    def look(self) -> Appearance:
        """Return the appearance the controls describe."""
        return self.viewer.wallpaper.look

    def sync(self) -> None:
        """Show the player's current appearance in the controls."""
        look = self.look
        self.accent.setIcon(swatch(look.color))
        self.accent.setText(look.color.upper())
        self.accent.setAccessibleName(f"Choose accent color, {look.color}")
        self.fonts.setCurrentIndex(self.fonts.findData(look.font))
        self.fonts.setToolTip(self.fonts.currentText())
        self.sizes.setCurrentIndex(self.sizes.findData(look.size))
        self.choose.setText("Change…" if look.wallpaper else "Choose image…")
        self.filename.setText(Path(look.wallpaper).name)
        self.filename.setToolTip(look.wallpaper)
        self.remove.setVisible(bool(look.wallpaper))
        self.mode.setCurrentText(look.mode)
        for slider, percent, value in ((self.opacity, self.percent, look.opacity),
                                       (self.background, self.background_percent, look.background_opacity)):
            with QSignalBlocker(slider):
                slider.setValue(value)
            percent.setFixedWidth(percent.fontMetrics().horizontalAdvance("100%") + 2)
            percent.setText(f"{value}%")
        available = not self.viewer.wallpaper.source.isNull()
        self.opacity.setEnabled(available)
        for widget in (self.opacity_label, self.opacity, self.percent, self.mode):
            widget.setVisible(available)
        if look.wallpaper and not available:
            self.message.setText("Wallpaper unavailable. Choose another image or remove it.")

    def _pick_color(self) -> None:
        color = QColorDialog.getColor(QColor(self.look.color), self, "Accent color")
        if color.isValid():
            self._change(accent=color.name())

    def _pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose wallpaper", self.look.wallpaper,
                                              "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if not path:
            return
        source = Wallpaper.read(path)
        if source.isNull():
            self.message.setText("Cannot open this image. Choose a valid image up to 64 megapixels.")
            return
        self._apply(replace(self.look, wallpaper=path), source)

    def _change(self, **changes) -> None:
        self._apply(replace(self.look, **changes), self.viewer.wallpaper.source)

    def _apply(self, look: Appearance, source: QPixmap) -> None:
        try:
            look.save()
        except OSError:
            self.viewer.preview_opacity(self.look.opacity, self.look.background_opacity)
            self.sync()
            self.message.setText("Could not save appearance. Check the settings folder permissions.")
            return
        self.viewer.set_appearance(look, source)
        self.message.clear()
        self.sync()
