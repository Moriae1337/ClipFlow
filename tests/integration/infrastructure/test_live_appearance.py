import json
import os

import pytest

pytest.importorskip("PySide6.QtMultimedia")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QColorDialog, QFileDialog, QLabel

from clipflow.live.window.main import LiveWindow
from clipflow.live.window.style import THEMES, Appearance, Wallpaper, appearance_file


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


def test_accent_picker_and_font_preserve_saved_theme(viewer, app, monkeypatch):
    panel = viewer.panels["settings"]
    editor = panel.appearance
    panel.loaded({"settings": []})
    assert editor.isVisible() and panel.detail.isHidden() and panel.list.isHidden()
    assert "Theme" not in [label.text() for label in editor.findChildren(QLabel)]
    look = Appearance(theme="Ember")
    viewer.set_appearance(look, viewer.wallpaper.source)
    editor.sync()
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
    monkeypatch.setattr("clipflow.live.window.style.mono_fonts", lambda: [font])
    editor.fonts.addItem(font, font)
    _activate(editor.fonts, font)
    _activate(editor.sizes, "16 px")
    app.processEvents()
    assert panel.title.palette().windowText().color() == QColor("#eeddcc")
    assert viewer.palette().window().color() == QColor(THEMES["Ember"].background)
    assert viewer.status.font().pixelSize() == 16
    assert Appearance.load() == Appearance(theme="Ember", size=16, font=font, accent="#eeddcc")
    editor.reset.click()
    assert editor.accent.text() == Appearance().color
    assert viewer.wallpaper.look == Appearance.load() == Appearance()


@pytest.mark.parametrize("accent", ["#000000", "#101010", "#0000ff", "#ff0000", "#55ff00", "#ffffff"])
def test_accent_picker_preserves_rgb_and_keeps_text_visible(viewer, app, monkeypatch, accent):
    panel = viewer.panels["settings"]
    editor = panel.appearance
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: QColor(accent))
    editor.accent.click()
    app.processEvents()
    assert editor.message.text() == ""
    assert editor.accent.text() == accent.upper()
    assert viewer.wallpaper.look == Appearance.load() == Appearance(accent=accent)
    assert editor.background.palette().accent().color() == QColor(accent)
    foreground = panel.title.palette().windowText().color()
    if accent in ("#55ff00", "#ffffff"):
        assert foreground == QColor(accent)
    else:
        assert foreground != QColor(accent)
        assert foreground.lightness() >= 150


def test_cancelled_or_unreadable_wallpaper_preserves_preferences(viewer, tmp_path, monkeypatch):
    editor = viewer.panels["settings"].appearance
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"invalid image")
    paths = iter(["", str(broken)])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (next(paths), ""))
    editor.choose.click()
    assert editor.message.text() == ""
    editor.choose.click()
    assert "Cannot open" in editor.message.text()
    assert viewer.wallpaper.look == Appearance.load() == Appearance()
    assert not editor.opacity.isEnabled()
    assert editor.opacity.isHidden() and editor.mode.isHidden()


def _background_pixel(viewer, widget):
    image = viewer.grab().toImage()
    point = widget.mapTo(viewer, QPoint(4, 4)) * image.devicePixelRatio()
    return image.pixelColor(point)


def test_invalid_background_opacity_preserves_wallpaper_opacity(app):
    appearance_file().write_text(json.dumps({"background_opacity": 25, "opacity": 0}), encoding="utf-8")
    assert Appearance.load() == Appearance(opacity=0)


def test_background_drag_works_without_wallpaper_and_keeps_media_opaque(viewer, app):
    panel = viewer.panels["settings"]
    editor = panel.appearance
    slider = editor.background
    assert slider.isVisible() and slider.value() == 100
    assert (slider.minimum(), slider.maximum()) == (60, 100)
    assert (editor.opacity.minimum(), editor.opacity.maximum()) == (0, 100)
    assert editor.opacity.isHidden()
    assert _background_pixel(viewer, panel).alpha() == 255
    center = slider.rect().center()
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=center)
    app.processEvents()
    value = slider.sliderPosition()
    assert 78 <= value <= 82
    assert editor.background_percent.text() == f"{value}%"
    alpha = pytest.approx(value * 255 / 100, abs=1)
    assert _background_pixel(viewer, panel).alpha() == alpha
    assert _background_pixel(viewer, viewer.header).alpha() == alpha
    assert Appearance.load().background_opacity == 100
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=center)
    assert Appearance.load() == Appearance(background_opacity=value)
    assert viewer.windowOpacity() == 1
    viewer.panels.toggle("settings")
    app.processEvents()
    assert _background_pixel(viewer, viewer.view).alpha() == alpha
    frame = QImage(20, 40, QImage.Format.Format_RGB32)
    frame.fill(QColor("red"))
    viewer.view.show_video(frame)
    assert _background_pixel(viewer, viewer.view) == QColor("black")
    rendered = viewer.grab().toImage()
    assert rendered.pixelColor(rendered.rect().center()) == QColor("red")
    viewer.panels.toggle("settings")
    assert _background_pixel(viewer, panel).alpha() == alpha
    slider.setValue(0)
    assert editor.background_percent.text() == "60%"
    assert Appearance.load().background_opacity == 60
    editor.reset.click()
    assert slider.value() == 100 and Appearance.load() == Appearance()


@pytest.fixture
def wallpaper(tmp_path, monkeypatch):
    path = tmp_path / "wallpaper.png"
    # A narrow wallpaper leaves the left edge uncovered only in Fit mode.
    image = QImage(10, 40, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    assert image.save(str(path))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    return path


def test_background_and_wallpaper_opacity_are_independent(viewer, wallpaper):
    panel = viewer.panels["settings"]
    editor = panel.appearance
    editor.choose.click()
    _background_pixel(viewer, panel)
    cache = viewer.wallpaper.canvas.cacheKey()
    editor.background.setValue(80)
    before = _background_pixel(viewer, panel)
    editor.opacity.setValue(90)
    after = _background_pixel(viewer, panel)
    assert before.alpha() == after.alpha() == 204
    assert before.red() < after.red()
    assert viewer.wallpaper.canvas.cacheKey() == cache
    assert Appearance.load() == Appearance(wallpaper=str(wallpaper), opacity=90, background_opacity=80)
    editor.remove.click()
    assert _background_pixel(viewer, panel).alpha() == 204
    assert editor.background.isVisible() and editor.opacity.isHidden()


def test_wallpaper_drag_previews_cached_image_and_saves_on_release(viewer, app, wallpaper):
    panel = viewer.panels["settings"]
    editor = panel.appearance
    slider = editor.opacity
    assert slider.isHidden() and editor.mode.isHidden()
    editor.choose.click()
    app.processEvents()
    assert slider.isVisible() and editor.mode.isVisible()
    before = panel.grab().toImage().pixelColor(3, 3)
    cache = viewer.wallpaper.canvas.cacheKey()
    end = QPoint(slider.width() - 1, slider.height() // 2)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
    QTest.mouseMove(slider, end)
    app.processEvents()
    assert editor.percent.text() == "100%"
    assert panel.grab().toImage().pixelColor(3, 3).red() > before.red()
    assert Appearance.load().opacity == 25
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=end)
    assert Appearance.load().opacity == 100
    assert viewer.wallpaper.canvas.cacheKey() == cache
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(1, end.y()))
    assert Appearance.load().opacity == 0
    assert panel.grab().toImage().pixelColor(3, 3) == QColor(THEMES["Graphite"].background)
    editor.remove.click()
    assert slider.isHidden() and editor.mode.isHidden()


@pytest.mark.parametrize("mode", ["Fill", "Fit", pytest.param("Tile", id=pytest.HIDDEN_PARAM)])
def test_wallpaper_is_dimmed_behind_controls_and_never_covers_media(viewer, app, wallpaper, mode):
    panel = viewer.panels["settings"]
    editor = panel.appearance
    editor.choose.click()
    editor.opacity.setValue(50)
    _activate(editor.mode, mode)
    app.processEvents()
    assert Appearance.load() == Appearance(wallpaper=str(wallpaper), opacity=50, mode=mode)
    assert not Wallpaper(Appearance.load()).source.isNull()
    shade = panel.grab().toImage().pixelColor(3, 3)
    viewer.panels.toggle("settings")
    app.processEvents()
    view = viewer.view
    empty = view.grab().toImage().pixelColor(3, 3)
    if mode == "Fit":
        assert empty == QColor(THEMES["Graphite"].background)
    else:
        assert 12 < shade.red() < 65 < empty.red() < 140
    image = QImage(str(wallpaper))
    image.fill(QColor("red"))
    view.show_still(image)
    frame = view.grab().toImage()
    assert frame.pixelColor(frame.rect().center()) == QColor("red")
    assert frame.pixelColor(3, 3) == QColor("black")
    viewer.panels.toggle("settings")
    editor.remove.click()
    assert not Appearance.load().wallpaper
    assert viewer.wallpaper.source.isNull()


def test_invalid_preferences_and_missing_wallpaper_are_recoverable(app, tmp_path):
    path = appearance_file()
    for invalid in ("{", "[]"):
        path.write_text(invalid, encoding="utf-8")
        assert Appearance.load() == Appearance()
    missing = str(tmp_path / "missing.png")
    path.write_text(json.dumps(dict(theme="Dusk", wallpaper=missing, size=400, mode=[], opacity=-1,
                                    background_opacity=True, accent="#zz0000", font="Unavailable font")), encoding="utf-8")
    look = Appearance.load()
    assert look == Appearance(theme="Dusk", wallpaper=missing)
    assert Wallpaper(look).source.isNull()


def test_save_error_preserves_current_accent(viewer, monkeypatch):
    def fail(self):
        raise PermissionError

    monkeypatch.setattr(Appearance, "save", fail)
    editor = viewer.panels["settings"].appearance
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: QColor("#eeddcc"))
    editor.accent.click()
    assert editor.accent.text() == Appearance().color
    assert viewer.wallpaper.look == Appearance()
    assert "Could not save" in editor.message.text()
