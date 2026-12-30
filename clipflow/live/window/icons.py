"""Line icons, colour dots and built-in illustrations, drawn from SVG."""

from typing import Optional

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from clipflow.live.window.art import svg as art_svg
from clipflow.live.window.style import SOFT

# 24x24 line icons, so every platform shows the same symbols.
ICONS = {
    "play": '<path d="M6,4 L20,12 L6,20 Z" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round"/>',
    "pause": '<path d="M8,5 V19 M16,5 V19" stroke="{c}" stroke-width="3" stroke-linecap="round"/>',
    "sound": '<path d="M3,9 H7 L12,5 V19 L7,15 H3 Z M15.5,9 Q18,12 15.5,15 M18.5,6 Q24,12 18.5,18" '
             'fill="none" stroke="{c}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    "muted": '<path d="M3,9 H7 L12,5 V19 L7,15 H3 Z M16,9.5 l5,5 M21,9.5 l-5,5" '
             'fill="none" stroke="{c}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    "loop": '<path d="M3,12 V10 Q3,6 7,6 H19 M16,3 l3,3 -3,3 M21,12 V14 Q21,18 17,18 H5 M8,15 l-3,3 3,3" '
            'fill="none" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "save": '<path d="M12,3.5 v11 M7.5,10.5 L12,15 l4.5,-4.5 M4,15.5 v4.5 h16 v-4.5" fill="none" stroke="{c}" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    "projects": '<path d="M3,6 h6 l2,2 h10 v11 h-18 z" fill="none" stroke="{c}" stroke-width="1.6" stroke-linejoin="round"/>',
    "settings": '<circle cx="12" cy="12" r="3.2" fill="none" stroke="{c}" stroke-width="1.6"/>'
                '<path d="M12,2.5 v3 M12,18.5 v3 M2.5,12 h3 M18.5,12 h3 M5.3,5.3 l2.1,2.1 M16.6,16.6 l2.1,2.1 '
                'M5.3,18.7 l2.1,-2.1 M16.6,7.4 l2.1,-2.1" stroke="{c}" stroke-width="1.8" stroke-linecap="round"/>'
                '<circle cx="12" cy="12" r="6.6" fill="none" stroke="{c}" stroke-width="1.6"/>',
    "library": '<path d="M4,4 v16 M8,4 v16 M12.5,4 v16 M15,5 l4.5,15" stroke="{c}" stroke-width="1.8" '
               'stroke-linecap="round"/>',
    "help": '<circle cx="12" cy="12" r="9" fill="none" stroke="{c}" stroke-width="1.6"/>'
            '<path d="M9.3,9.5 a2.8,2.8 0 1 1 3.9,2.6 c-0.8,0.4 -1.2,0.9 -1.2,1.9 v0.6" fill="none" stroke="{c}" '
            'stroke-width="1.6" stroke-linecap="round"/><circle cx="12" cy="17.3" r="1.1" fill="{c}"/>',
    "pen": '<path d="M4,20 l1,-4.5 L16,4.5 l3.5,3.5 L8.5,19 z M13.5,7 l3.5,3.5" fill="none" stroke="{c}" '
           'stroke-width="1.7" stroke-linejoin="round"/>',
    "arrow": '<path d="M4.5,19.5 L19,5 M9.5,5 H19 V14.5" fill="none" stroke="{c}" stroke-width="1.8" '
             'stroke-linecap="round" stroke-linejoin="round"/>',
    "fullscreen": '<path d="M4,9 V4 h5 M15,4 h5 v5 M20,15 v5 h-5 M9,20 H4 v-5" fill="none" stroke="{c}" '
                  'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "undo": '<path d="M8.5,4.5 L4,9 l4.5,4.5 M4,9 h10 a5,5 0 0 1 0,10 h-5" fill="none" stroke="{c}" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
}


def _render(document: bytes, size: QSize) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(document))
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return pixmap


def _drawn(body: str) -> QPixmap:
    document = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'.encode()
    return _render(document, QSize(48, 48))


def icon(name: str, lit: Optional[str] = None, *, normal: str = SOFT) -> QIcon:
    """A line icon that brightens on hover and takes the `lit` colour while its button is checked."""
    result = QIcon()
    hover = "#FFFFFF" if normal == SOFT else QColor(normal).lighter(115).name()
    for mode, color in ((QIcon.Mode.Normal, normal), (QIcon.Mode.Active, hover),
                        (QIcon.Mode.Disabled, "#464D50")):
        result.addPixmap(_drawn(ICONS[name].format(c=color)), mode)
        if lit and mode != QIcon.Mode.Disabled:
            result.addPixmap(_drawn(ICONS[name].format(c=lit)), mode, QIcon.State.On)
    return result


def swatch(color: str) -> QIcon:
    """A dot of `color`."""
    return QIcon(_drawn(f'<circle cx="12" cy="12" r="8" fill="{color}" stroke="#A6B0B4" stroke-width="1.6"/>'))


def illustration(key: str, width: int = 240) -> QPixmap:
    """Draw a built-in illustration at a 2:1 ratio."""
    return _render(art_svg(key), QSize(width, width // 2))
