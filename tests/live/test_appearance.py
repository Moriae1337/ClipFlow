import json
import os

import pytest

pytest.importorskip("PySide6.QtMultimedia")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QColorDialog

from clipflow.live.window.main import LiveWindow
from clipflow.live.window.ui.style import Appearance, Wallpaper, appearance_file


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    application = QApplication.instance() or QApplication([])
    palette = application.palette()
    yield application
    application.setPalette(palette)


@pytest.fixture
def viewer(app, tmp_path, monkeypatch):
    folder = tmp_path / "live"
    folder.mkdir()
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path)
    try:
        panel = window.panels["settings"]
        monkeypatch.setattr(panel, "prepare", lambda: None)
        monkeypatch.setattr(panel, "ask", lambda *args: None)
        window.show()
        window.panels.toggle("settings")
        panel.nav.setCurrentRow(panel.nav.count() - 1)
        app.processEvents()
        yield window
    finally:
        window.close()
        app.processEvents()


def _activate(combo, text):
    combo.setCurrentText(text)
    combo.activated.emit(combo.currentIndex())


def test_accent_picker_and_font_apply_and_save(viewer, app, monkeypatch):
    panel = viewer.panels["settings"]
    editor = panel.appearance
    panel.loaded({"settings": []})
    assert editor.isVisible() and panel.detail.isHidden() and panel.list.isHidden()
    look = viewer.wallpaper.look
    assert editor.accent.text() == look.color
    assert not editor.accent.icon().isNull()
    colors = iter([QColor(), QColor("#eeddcc")])
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: next(colors))
    editor.accent.click()
    assert viewer.wallpaper.look == look
    editor.accent.click()
    assert editor.accent.text() == "#EEDDCC"
    assert editor.message.text() == ""
    font = "Example Mono"
    monkeypatch.setattr("clipflow.live.window.ui.style.mono_fonts", lambda: [font])
    editor.fonts.addItem(font, font)
    _activate(editor.fonts, font)
    _activate(editor.sizes, "16 px")
    app.processEvents()
    assert panel.title.palette().windowText().color() == QColor("#eeddcc")
    assert viewer.status.font().pixelSize() == 16
    assert Appearance.load() == Appearance(size=16, font=font, accent="#eeddcc")
    editor.reset.click()
    assert editor.accent.text() == Appearance().color
    assert viewer.wallpaper.look == Appearance.load() == Appearance()


def test_invalid_preferences_and_missing_wallpaper_are_recoverable(app, tmp_path):
    path = appearance_file()
    for invalid in ("{", "[]"):
        path.write_text(invalid, encoding="utf-8")
        assert Appearance.load() == Appearance()
    missing = str(tmp_path / "missing.png")
    path.write_text(json.dumps(dict(theme="Dusk", wallpaper=missing, size=400, mode=[], opacity=-1,
                                    background_opacity=True, accent="#zz0000", font="Unavailable font")), encoding="utf-8")
    look = Appearance.load()
    assert look == Appearance(wallpaper=missing)
    assert Wallpaper(look).source.isNull()
