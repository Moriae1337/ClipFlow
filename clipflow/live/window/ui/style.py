"""Live's local appearance, wallpaper and widget styles."""

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImageReader, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

from clipflow.core.files import write_json_atomic
from clipflow.core.project_folder import settings_file

GREEN, AMBER, BLUE, RED, DIM, TEXT, SOFT = "#68E09F", "#FFC172", "#9FCBFA", "#FF9678", "#98A3A9", "#D9DEDF", "#BAC4C8"
FONT = ["Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "monospace"]
ACCENT = "palette(link)"
ACCENT_FILL = "palette(accent)"
CARD = "palette(alternate-base)"
CHANGE = "#5DCAA5"  # What changed between versions.
AGENT = "#AFA9EC"  # The agent's own words: a different colour from ClipFlow's facts.
STATUS_COLORS = dict(resolved=DIM, in_progress="#77B7FF", addressed=GREEN, needs_review=RED)  # Of notes.
ARROW = Path(__file__).with_name("arrow.svg").as_posix()  # Style sheets take the arrow of a list as a file.
# The window, its cards, its fields and the selection. `CARD` and the accents above follow the Qt palette.
BACKGROUND, CARD_FILL, FIELD, SELECTION = "#0C0D0F", "#15181A", "#181B1E", "#24302A"
SIZES = (12, 13, 14, 15, 16)
MODES = ("Fill", "Fit", "Tile")
MIN_BACKGROUND_OPACITY = 60


def appearance_file() -> Path:
    """Return the file that keeps the appearance."""
    return settings_file().with_suffix(".appearance.json")


def enable_background_alpha(window: QWidget) -> bool:
    """Let Windows composite per-pixel alpha while keeping the native title bar."""
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return True

    import ctypes
    from ctypes import wintypes

    class BlurBehind(ctypes.Structure):
        _fields_ = [("flags", wintypes.DWORD), ("enable", wintypes.BOOL),
                    ("region", wintypes.HANDLE), ("transition", wintypes.BOOL)]

    # Use an off-window blur region so only alpha composition affects the client area.
    gdi = ctypes.WinDLL("gdi32")
    gdi.CreateRectRgn.restype = wintypes.HANDLE
    region = gdi.CreateRectRgn(0, 0, -1, -1)
    if not region:
        return False
    try:
        options = BlurBehind(0x1 | 0x2, True, region, False)  # DWM_BB_ENABLE | DWM_BB_BLURREGION
        enable = ctypes.WinDLL("dwmapi").DwmEnableBlurBehindWindow
        return enable(wintypes.HWND(window.winId()), ctypes.byref(options)) == 0
    finally:
        gdi.DeleteObject(wintypes.HANDLE(region))


def mono_fonts() -> list[str]:
    """Offer installed fixed-width fonts, excluding vertical writing variants."""
    return [name for name in QFontDatabase.families() if not name.startswith("@") and QFontDatabase.isFixedPitch(name)]


def _accent_foreground(value: str) -> str:
    """Lighten low-luminance accents for text, icons and focus outlines."""
    color = QColor(value)
    rgb = color.redF(), color.greenF(), color.blueF()
    for step in range(0, 100, 5):
        tint = [c + (1 - c) * step / 100 for c in rgb]
        red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in tint)
        if 0.2126 * red + 0.7152 * green + 0.0722 * blue >= 0.35:
            return QColor.fromRgbF(*tint).name()
    return "#ffffff"


@dataclass(frozen=True)
class Appearance:
    """Preferences shared by Live windows across projects."""

    accent: str = ""
    font: str = ""
    size: int = 13
    wallpaper: str = ""
    opacity: int = 25
    mode: str = "Fill"
    background_opacity: int = 100

    @property
    def color(self) -> str:
        """Return the accent colour, green when none was picked."""
        return self.accent or GREEN

    @property
    def foreground(self) -> str:
        """Use the same readable accent for styled text and pre-rendered icons."""
        return _accent_foreground(self.color)

    @classmethod
    def load(cls) -> "Appearance":
        """Ignore invalid fields without losing other preferences."""
        try:
            values = json.loads(appearance_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(values, dict):
            return cls()
        accent, font = values.get("accent"), values.get("font")
        path, opacity, mode, size = (values.get(key) for key in ("wallpaper", "opacity", "mode", "size"))
        background = values.get("background_opacity")
        return cls(
            accent=accent if isinstance(accent, str) and re.fullmatch("#[0-9a-fA-F]{6}", accent) else "",
            font=font if font and font in mono_fonts() else "",
            size=size if isinstance(size, int) and size in SIZES else cls.size,
            wallpaper=path if isinstance(path, str) and "\0" not in path and Path(path).is_absolute() else "",
            opacity=opacity if type(opacity) is int and 0 <= opacity <= 100 else cls.opacity,
            background_opacity=(
                background if type(background) is int and MIN_BACKGROUND_OPACITY <= background <= 100
                else cls.background_opacity
            ),
            mode=mode if mode in MODES else cls.mode,
        )

    def save(self) -> None:
        """Write the appearance beside the settings."""
        write_json_atomic(appearance_file(), asdict(self))

    def apply(self, window: QWidget) -> None:
        """Refresh existing and lazily created controls in the Live process."""
        palette = QApplication.palette()
        role = QPalette.ColorRole
        for key, color in ((role.Window, BACKGROUND), (role.AlternateBase, CARD_FILL),
                           (role.Base, FIELD), (role.Highlight, SELECTION),
                           (role.Accent, self.color), (role.Link, self.foreground),
                           (role.WindowText, TEXT), (role.Text, TEXT), (role.Button, CARD_FILL),
                           (role.ButtonText, TEXT), (role.HighlightedText, TEXT)):
            palette.setColor(key, QColor(color))
        QApplication.setPalette(palette)
        font = QFont()
        font.setFamilies([self.font] if self.font else FONT)
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPixelSize(self.size)
        window.setFont(font)
        families = ", ".join(json.dumps(name, ensure_ascii=False) for name in font.families())
        window.setStyleSheet(f"QWidget {{ font-family: {families}; font-size: {self.size}px; }}" + STYLE)


class Wallpaper:
    """Cache a single scaled image shared by the window and its panels."""

    def __init__(self, look: Appearance) -> None:
        self.canvas = QPixmap()
        self.look = look
        self.opacity = look.opacity
        self.background_opacity = look.background_opacity
        self.source = self.read(look.wallpaper) if look.wallpaper else QPixmap()

    def update(self, look: Appearance, source: QPixmap) -> None:
        """Use another appearance and read its picture."""
        if source.cacheKey() != self.source.cacheKey() or look.mode != self.look.mode:
            self.canvas = QPixmap()
        self.look = look
        self.opacity = look.opacity
        self.background_opacity = look.background_opacity
        self.source = source

    @property
    def image_visible(self) -> bool:
        """Whether a picture lies behind the window."""
        return not self.source.isNull() and self.opacity > 0

    @staticmethod
    def read(path: str) -> QPixmap:
        """Decode one still at a bounded resolution, honoring camera orientation."""
        reader = QImageReader(path)
        if reader.format().data() not in (b"png", b"jpeg", b"webp", b"bmp"):
            return QPixmap()
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isEmpty() or size.width() * size.height() > 64_000_000:
            return QPixmap()
        if max(size.width(), size.height()) > 3840:
            reader.setScaledSize(size.scaled(3840, 3840, Qt.AspectRatioMode.KeepAspectRatio))
        return QPixmap.fromImage(reader.read())

    def draw(self, widget: QWidget, painter: QPainter, *, dim: bool = True) -> None:
        """Replace underlying pixels before drawing controls or text over the background."""
        background = QColor(BACKGROUND)
        if not self.image_visible:
            if not dim:
                background = QColor("black")
            background.setAlphaF(self.background_opacity / 100)
            painter.save()
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.fillRect(widget.rect(), background)
            painter.restore()
            return
        window = widget.window()
        size = window.size()
        if self.canvas.size() != size:
            self.canvas = QPixmap(size)
            self.canvas.fill(background)
            layer = QPainter(self.canvas)
            if self.look.mode == "Tile":
                layer.drawTiledPixmap(self.canvas.rect(), self.source)
            else:
                ratio = Qt.AspectRatioMode
                fit = ratio.KeepAspectRatio if self.look.mode == "Fit" else ratio.KeepAspectRatioByExpanding
                target = QRect(QPoint(), self.source.size().scaled(size, fit))
                target.moveCenter(self.canvas.rect().center())
                layer.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                layer.drawPixmap(target, self.source)
            layer.end()
        painter.drawPixmap(-widget.mapTo(window, QPoint()), self.canvas)
        # Blend after scaling so both sliders reuse the same pixmap.
        strength = self.opacity / 100 * (0.28 if dim else 1)
        if strength < 1:
            background.setAlphaF(1 - strength)
            painter.fillRect(widget.rect(), background)
        if self.background_opacity < 100:
            painter.save()
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
            background.setAlphaF(self.background_opacity / 100)
            painter.fillRect(widget.rect(), background)
            painter.restore()


MENU = (f"QMenu {{ background: palette(base); border: 1px solid #23292B; color: {TEXT}; }}"
        " QMenu::item:selected { background: palette(highlight); } QMenu::item:disabled { color: #6C7579; }")

STYLE = f"""
QWidget {{ color: {TEXT}; }}
QWidget#root {{ background: palette(window); }}
QPushButton {{ background: transparent; border: none; padding: 4px 6px; }}
QPushButton:hover {{ color: white; }}
QPushButton:disabled {{ color: #464D50; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 11px; height: 11px; border: 1px solid {DIM}; background: palette(window); }}
QCheckBox::indicator:checked {{ background: {ACCENT_FILL}; border-color: {ACCENT}; }}
QComboBox {{ background: palette(base); border: 1px solid #464D50; padding: 3px 8px; }}
QComboBox::drop-down {{ border: none; width: 16px; }}
QComboBox QAbstractItemView {{ background: palette(base); border: 1px solid #23292B; selection-background-color: palette(highlight); }}
QSlider::groove:horizontal {{ height: 2px; background: #3A4144; }}
QSlider::sub-page:horizontal {{ background: {ACCENT_FILL}; }}
QSlider::handle:horizontal {{ width: 6px; margin: -6px 0; background: {TEXT}; border-radius: 1px; }}
QSlider:disabled {{ color: #464D50; }}
QScrollBar:vertical {{ width: 12px; background: transparent; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3A4144; border-radius: 4px; min-height: 36px; margin: 0 2px; }}
QScrollBar::handle:vertical:hover {{ background: {ACCENT_FILL}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""

PANEL_STYLE = f"""
QFrame#panel {{ background: palette(window); }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ border: none; padding: 0; margin: 0 0 4px 0; }}
QListWidget::item:selected {{ background: transparent; }}
QLineEdit {{ background: palette(base); border: 1px solid #464D50; padding: 4px 6px; selection-background-color: palette(highlight); }}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QScrollArea {{ background: transparent; border: none; }}
"""
