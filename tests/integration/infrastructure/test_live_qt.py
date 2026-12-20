import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtMultimedia")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from clipflow.application import live_activity  # noqa: E402
from clipflow.application.live_media import publish  # noqa: E402
from clipflow.interfaces.commands.live_qt import LiveWindow  # noqa: E402


def _movie(path: Path, color: str, seconds: float = 2) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=160x90:rate=24:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-vf", f"drawbox=c={color}:t=8",
                    "-c:v", "libx264", "-bf", "3", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def _wait(condition, seconds=10.0):
    app = QApplication.instance()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def _key(window, key, mods=Qt.KeyboardModifier.NoModifier):
    window.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, mods))


def test_qt_player_follows_versions_and_steps_exact_frames(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    first = publish(_movie(tmp_path / "a.mp4", "red"), folder)
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None), window.status.text()
        assert window.versions.count() == 1 and window.meta["count"] == 48
        assert window.rate.text() == "24fps"

        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: window.screen.still is not None)
        assert window.frame == 1 and window.counter.text() == "F1/48"
        _key(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        # Shift steps 5% of the clip: two of these 48 frames.
        assert _wait(lambda: window.frame == 3 and window.media.position() == round(3 / 24 * 1000))
        _key(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
        assert window.frame == 27
        _key(window, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
        assert window.frame == 25 and window.clock.text() == "00:00:01:01"
        _key(window, Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier)
        _key(window, Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier)
        assert window.frame == 0

        # A new render becomes current while "latest" is on and opens at the same moment.
        _key(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
        assert _wait(lambda: window.media.position() == 1000)
        time.sleep(0.05)
        second = publish(_movie(tmp_path / "b.mp4", "blue"), folder)
        assert _wait(lambda: window.versions.count() == 2 and window.meta is not None
                     and window.current["path"] == second)
        assert window.versions.currentText().startswith("V01")
        assert abs(window.at - 1.0) < 0.05

        _key(window, Qt.Key.Key_PageUp)
        assert window.current["path"] == first and not window.latest.isChecked()

        # The agent's marker shows on the bar; with tracking on, the player jumps to it.
        live_activity.mark(folder, live_activity.revision_key(first), 1.5, "edit", "Tighter cut here", None)
        _key(window, Qt.Key.Key_G)
        assert window.track.isChecked()
        live_activity.mark(folder, live_activity.revision_key(first), 0.5, "edit", "Look here", None)
        assert _wait(lambda: window.seek.agent == 0.5 and window.frame == 12), (window.seek.agent, window.frame, window.meta is not None, window.track.isChecked(), window.marker_seen)

        (folder / ".session.json").write_text(json.dumps(dict(title="Cut", message="Rendering", previous=[])))
        assert _wait(lambda: window.task.text() == "> Cut / Rendering")

        # The question-mark button and F1 open the help panel; Esc and F1 close it.
        window.buttons["help"].click()
        assert window.help.isVisible() and window.buttons["help"].styleSheet()
        window.help.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        assert not window.help.isVisible() and not window.buttons["help"].styleSheet()
        _key(window, Qt.Key.Key_F1)
        assert window.help.isVisible()
        _key(window, Qt.Key.Key_F1)
        assert not window.help.isVisible()
        window.mute.click()
        assert window.audio.isMuted()
    finally:
        window.close()
        app.processEvents()


def test_qt_panels_switch_projects_save_settings_and_browse_library(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import soundfile

    app = QApplication.instance() or QApplication([])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for name in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder)
    publish(_movie(tmp_path / "b.mp4", "blue"), tmp_path / "output/second/output/live")
    publish(_movie(tmp_path / "c.mp4", "green"), tmp_path / "output/second/output/live")
    (tmp_path / "sfxs").mkdir()
    soundfile.write(str(tmp_path / "sfxs/hit.wav"), np.zeros(2205), 22050)
    tone = np.sin(np.arange(22050 * 2) / 22050 * 2 * np.pi * 330) * 0.3
    (tmp_path / "edit").mkdir()
    soundfile.write(str(tmp_path / "edit/song.wav"), tone, 22050)
    (tmp_path / "overlays").mkdir()
    glow = np.zeros((90, 160, 4), np.uint8)
    glow[20:70, 40:120] = (40, 200, 255, 200)
    cv2.imwrite(str(tmp_path / "overlays/glow.png"), glow)
    _movie(tmp_path / "overlays/leak.mp4", "white")
    (tmp_path / "overlays/words.ass").write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 480\nPlayResY: 270\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, Outline, Alignment\n"
        "Style: Default,Arial,40,&H0000FFFF,2,2\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:40.00,0:00:44.00,Default,,0,0,0,,Big title\n", encoding="utf8")
    scene = tmp_path / "output/mcp/blender-1/v001"
    scene.mkdir(parents=True)
    _movie(scene / "title.mp4", "yellow")
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None)
        assert all(not button.icon().isNull() for button in window.buttons.values())

        _key(window, Qt.Key.Key_P, Qt.KeyboardModifier.ControlModifier)
        projects = window.panels["projects"]
        assert _wait(lambda: projects.projects.count() == 2)
        names = [projects.projects.item(i).data(Qt.ItemDataRole.UserRole)["name"] for i in range(2)]
        projects.projects.setCurrentRow(names.index("second"))
        projects.activate()
        assert _wait(lambda: projects.isHidden() and window.versions.count() == 2 and window.meta is not None)
        assert window.session.folder == tmp_path / "output/second/output/live"

        _key(window, Qt.Key.Key_Comma, Qt.KeyboardModifier.ControlModifier)
        settings_panel = window.panels["settings"]
        assert projects.isHidden() and not settings_panel.isHidden()
        # Integrations come first: features on this computer, then online services; raw folders wait behind
        # "advanced".
        from clipflow.application import api_keys

        def shown():
            return [settings_panel.list.item(i).data(Qt.ItemDataRole.UserRole)
                    for i in range(settings_panel.list.count())]
        assert _wait(lambda: settings_panel.list.count() == 2 + 11 + len(api_keys.KEYS))
        cards = [c for c in shown() if c and c["kind"] == "feature"]
        assert "capcut" not in {c["id"] for c in cards}
        assert [c["label"] for c in cards][:2] == ["Whisper", "CLAP"]
        titles = next(i for i, c in enumerate(shown()) if c and c.get("id") == "titles")
        settings_panel.list.setCurrentRow(titles)
        assert not settings_panel.part.isHidden() and settings_panel.part.count() == 2  # Node.js and HyperFrames
        assert settings_panel.key.text() == ""  # No variable names unless advanced.
        settings_panel.nav.setCurrentRow(1)  # General: files, library and the agent under headers.
        def general():
            return [settings_panel.list.item(i).data(Qt.ItemDataRole.UserRole) or {}
                    for i in range(settings_panel.list.count())]
        assert "CLIPFLOW_CACHE_DIR" not in {row.get("key") for row in general()}
        assert {"CLIPFLOW_DATA_DIR", "CLIPFLOW_SFX_CONFIG", "system:codex"} <= {row.get("key") for row in general()}
        assert settings_panel.selected_id() == "CLIPFLOW_DATA_DIR"  # Headers are skipped.
        settings_panel.advanced.setChecked(True)
        keys = general()
        settings_panel.list.setCurrentRow(next(i for i, row in enumerate(keys) if row.get("key") == "CLIPFLOW_CACHE_DIR"))
        assert not settings_panel.art.pixmap().isNull() and settings_panel.key.text() == "Variable: CLIPFLOW_CACHE_DIR"
        settings_panel.save("relative/path")
        assert _wait(lambda: settings_panel.message.text().startswith("Use a full path")), settings_panel.message.text()
        settings_panel.save(str(tmp_path / "cache"))
        assert _wait(lambda: settings_panel.message.text() == "Saved Cache."), settings_panel.message.text()
        assert settings_panel.selected_id() == "CLIPFLOW_CACHE_DIR"

        # Online services keep API keys out of settings.json and never show them back.
        real = api_keys._keyring
        api_keys._keyring = lambda: None  # No credential store: the separate owner-only file.
        try:
            settings_panel.nav.setCurrentRow(0)
            settings_panel.list.setCurrentRow(next(i for i, c in enumerate(shown()) if c and c["kind"] == "api_key"))
            assert settings_panel.selected_id() == "PIXABAY_API_KEY" and not settings_panel.secret.isHidden()
            settings_panel.secret.setText("pixabay-test-7777")
            settings_panel.save_key()
            assert _wait(lambda: settings_panel.message.text().startswith("Saved."))
            assert settings_panel.secret.text() == "" and "\u20267777" in settings_panel.state.text()
            assert "pixabay-test" not in (tmp_path / "settings.json").read_text()
            settings_panel.save_key(remove=True)
            assert _wait(lambda: settings_panel.message.text() == "Removed.")
            assert not (tmp_path / "secrets.json").exists()
        finally:
            api_keys._keyring = real
        assert json.loads((tmp_path / "settings.json").read_text())["CLIPFLOW_CACHE_DIR"] == str(tmp_path / "cache")

        _key(window, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
        library = window.panels["library"]
        preview = library.preview
        assert _wait(lambda: library.tabs.count() == 3 and library.list.count() > 10)

        # Effects loop on the built-in clip; one click shows the plain clip at the same frame.
        assert _wait(lambda: preview.mode == "clip" and preview.playing(), 30)
        assert preview.effect.isVisible() and "built-in sample" in library.detail.text()
        start = preview.clip_frame
        assert _wait(lambda: preview.clip_frame != start)
        preview.toggle_play()
        held = preview.clip_frame
        preview.effect.click()
        assert preview.effect.text() == "effect off" and preview.clip_frame == held
        preview.seek.setValue(5)
        preview.seek.sliderMoved.emit(5)
        assert preview.clip_frame == 5

        # Sounds and music play with a waveform and a position bar.
        library.choose("audio")
        assert _wait(lambda: preview.mode == "audio" and preview.player.source().fileName() == "hit.wav")
        assert preview.play.isVisible() and not preview.effect.isVisible() and preview.seek.isVisible()
        library.choose("media")
        assert _wait(lambda: library.group.findText("Music") >= 0)
        library.group.setCurrentText("Music")
        assert _wait(lambda: preview.mode == "audio" and preview.player.source().fileName() == "song.wav")
        preview.toggle_play()
        assert _wait(lambda: preview.player.position() > 0 and "/" in preview.clock.text())
        preview.toggle_play()
        assert not preview.playing()

        # Overlays play over the clip: PNG with alpha, opaque video with screen blending, .ass with libass.
        library.choose("visual")
        assert _wait(lambda: library.group.findText("Assets") >= 0)
        library.group.setCurrentText("Assets")
        assert _wait(lambda: library.list.count() == 3)
        for row, kind in enumerate(("glow", "leak", "words")):
            library.list.setCurrentRow(row)
            assert _wait(lambda k=kind: library.item["title"] == k and preview.mode == "clip"
                         and preview.clip["key"] == library.item["key"], 30), kind
            assert preview.effect.text() == "overlay on"
            plain, treated = preview.clip["plain"], preview.clip["treated"]
            assert any(not np.array_equal(a, b) for a, b in zip(plain, treated)), kind
        assert "moved to the start" in library.detail.text()

        # Saved scenes and analyzed sources play as videos with sound.
        library.group.setCurrentText("Scenes")
        library.subtype.setCurrentText("Blender")
        assert _wait(lambda: preview.mode == "video" and preview.player.source().fileName() == "title.mp4")
        preview.toggle_play()
        assert _wait(lambda: preview.player.position() > 0)
        library.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        assert library.isHidden() and not preview.playing()

        _key(window, Qt.Key.Key_T, Qt.KeyboardModifier.ControlModifier)
        assert window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    finally:
        window.close()
        app.processEvents()


def test_qt_review_keys_notes_range_loop_compare_and_open(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    first = publish(_movie(tmp_path / "a.mp4", "red"), folder)
    second = publish(_movie(tmp_path / "b.mp4", "blue"), folder)
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == second)

        # The version list opens above its box, toward the picture, never off the window bottom.
        window.versions.showPopup()
        popup = window.versions.view().window()
        assert popup.isVisible()
        assert popup.geometry().bottom() <= window.versions.mapToGlobal(QPoint(0, 0)).y()
        window.versions.hidePopup()

        # [ and ] mark a range, M writes a note for it and Enter saves.
        window.step(10 - window.frame)
        _key(window, Qt.Key.Key_BracketLeft)
        window.step(20 - window.frame)
        _key(window, Qt.Key.Key_BracketRight)
        assert window.range == [10, 20] and window.seek.range[0] is not None
        _key(window, Qt.Key.Key_M)
        assert window.note_panel.writing and window.note_panel.title.text() == "V1  F10-20"
        _key(window, Qt.Key.Key_Space)  # Keys go to the comment box, not to playback.
        assert window.media.playbackState() != window.media.PlaybackState.PlayingState
        window.note_panel.comment.setText("Hold the blue frame longer")
        window.note_panel.comment.returnPressed.emit()
        assert _wait(lambda: window.note_panel.isHidden() and len(window.note_rows) == 1)
        assert window.notes.text() == "notes 1" and window.seek.notes

        # Up/Down jump between notes and open the list; resolve only by the user.
        _key(window, Qt.Key.Key_End)
        assert window.frame == 47
        _key(window, Qt.Key.Key_Up)
        assert _wait(lambda: window.frame == 10) and not window.note_panel.isHidden()
        assert window.note_panel.title.text() == "pending  /  original"
        window.note_panel.decision.click()
        assert _wait(lambda: window.note_rows[0]["status"] == "resolved")
        assert window.notes.text() == "notes 0" and window.note_panel.decision.text() == "reopen"
        _key(window, Qt.Key.Key_N)
        assert window.note_panel.isHidden()

        # L loops the range; Tab walks the versions round (V01 -> V00 -> V01) and carries the range.
        _key(window, Qt.Key.Key_L)
        assert window.looping and window.loop.text() == "looping"
        window.event(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier))
        assert _wait(lambda: window.current["path"] == first and window.meta is not None)
        assert window.range == [10, 20] and window.looping
        window.event(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier))
        assert _wait(lambda: window.current["path"] == second and window.meta is not None)
        window.event(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier))
        assert _wait(lambda: window.current["path"] == first and window.meta is not None)
        _key(window, Qt.Key.Key_Escape)
        assert window.range == [None, None] and not window.looping

        # The other note was written on V01; from V00 it shows only as a mapped or missing match.
        _key(window, Qt.Key.Key_N)
        assert window.note_panel.title.text().endswith("original only - no unique match")
        window.note_panel.original_button.click()
        assert _wait(lambda: window.current["path"] == second and window.meta is not None and window.frame == 10), (window.current["path"].name, window.meta is not None, window.frame, window.note_panel.note())
        _key(window, Qt.Key.Key_Escape)

        # A click on the agent's triangle lands exactly on its position; Enter never triggers a button.
        jumps = []
        window.seek.to_agent.connect(jumps.append)
        window.seek.agent = 0.75
        QTest.mouseClick(window.seek, Qt.MouseButton.LeftButton, pos=QPoint(round(window.seek._x(0.75)),
                                                                             window.seek.height() - 2))
        assert jumps == [0.75]
        _key(window, Qt.Key.Key_Return)

        # Ctrl+O and drag and drop open a video as a new V00.
        window.open_video(str(_movie(tmp_path / "c.mp4", "green")), confirm=False)
        assert _wait(lambda: window.versions.count() == 1 and window.meta is not None, 30)
    finally:
        window.close()
        app.processEvents()


def test_qt_tab_walks_versions_round(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = [publish(_movie(tmp_path / f"{name}.mp4", color), folder)
             for name, color in (("a", "red"), ("b", "blue"), ("c", "green"))]
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.show()
    tab = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
    back = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        window.step(12 - window.frame)
        assert _wait(lambda: window.screen.still is not None)
        # Record every rail value and frame counter the player shows while it switches versions.
        rail_values, frames = [], []
        set_value, show_clock = window.seek.setValue, window._show_clock
        window.seek.setValue = lambda value: (rail_values.append(value), set_value(value))[1]
        window._show_clock = lambda: (show_clock(), frames.append(window.counter.text()))[0]
        for expected in (0, 1, 2, 0):  # From V02, Tab wraps to V00 and keeps going.
            window.event(tab)
            assert _wait(lambda e=expected: window.current["path"] == paths[e] and window.meta is not None)
            assert _wait(lambda: window.frame == 12)
        window.event(back)
        assert _wait(lambda: window.current["path"] == paths[2] and window.meta is not None)
        # Nothing jumped back to the start on the way: the handle stayed on the moment (0.5 s).
        assert rail_values and all(abs(value - 500) <= 80 for value in rail_values), rail_values
        assert frames and {text.split("/")[0] for text in frames} == {"F12"}, frames
        window.seek.setValue, window._show_clock = set_value, show_clock

        # A click on the rail while playing jumps there instead of stepping one page.
        window.audio.setMuted(True)
        window.toggle_play()
        assert _wait(lambda: window.media.playbackState() == window.media.PlaybackState.PlayingState)
        rail = window.seek
        spot = QPointF(rail.width() * 0.75, rail.height() / 2)
        rail.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, spot, rail.mapToGlobal(spot),
                                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                                         Qt.KeyboardModifier.NoModifier))
        rail.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, spot, rail.mapToGlobal(spot),
                                           Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                                           Qt.KeyboardModifier.NoModifier))
        assert _wait(lambda: 1200 <= window.media.position() <= 2000), window.media.position()
        assert window.media.playbackState() == window.media.PlaybackState.PlayingState
        window.toggle_play()

        # Tab while playing keeps playing from the same moment; the rail never runs back toward the start.
        window.go_to_time(0.2)
        window.toggle_play()
        assert _wait(lambda: window.media.position() >= 300)
        rail_values.clear()
        window.seek.setValue = lambda value: (rail_values.append(value), set_value(value))[1]
        start = window.media.position()
        window.event(tab)
        assert _wait(lambda: window.current["path"] == paths[0] and window.meta is not None)
        assert _wait(lambda: window.media.position() >= start + 200), window.media.position()
        assert window.media.playbackState() == window.media.PlaybackState.PlayingState
        window.seek.setValue = set_value
        assert rail_values and min(rail_values) >= start - 80, (start, rail_values)
        window.toggle_play()

        # The wheel zooms at the cursor: the image point under it stays put.
        screen = window.screen
        assert _wait(lambda: screen._image() is not None)
        image = screen._image()
        spot = QPointF(screen.width() * 0.3, screen.height() * 0.4)
        before = screen.target(image)
        under = ((spot.x() - before.x()) / before.width(), (spot.y() - before.y()) / before.height())
        wheel = QWheelEvent(spot, screen.mapToGlobal(spot), QPoint(), QPoint(0, 240), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        screen.wheelEvent(wheel)
        after = screen.target(image)
        assert abs(screen.zoom - 1.5625) < 1e-6
        assert abs((spot.x() - after.x()) / after.width() - under[0]) < 1e-3
        assert abs((spot.y() - after.y()) / after.height() - under[1]) < 1e-3

        # A drag pans; the zoom survives Tab so details compare across versions; 0 fits again.
        center = QPointF(screen.center)
        press = QPointF(100, 100)
        screen.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, press, screen.mapToGlobal(press),
                                           Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                                           Qt.KeyboardModifier.NoModifier))
        move = QPointF(60, 100)
        screen.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, move, screen.mapToGlobal(move),
                                          Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                                          Qt.KeyboardModifier.NoModifier))
        screen.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, move, screen.mapToGlobal(move),
                                             Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                                             Qt.KeyboardModifier.NoModifier))
        assert screen.center.x() > center.x()
        window.event(tab)
        assert _wait(lambda: window.current["path"] == paths[1] and window.meta is not None)
        assert screen.zoom > 1
        assert _wait(lambda: screen._image() is not None)
        _key(window, Qt.Key.Key_Minus)
        assert abs(screen.zoom - 1.25) < 1e-6
        _key(window, Qt.Key.Key_0)
        assert screen.zoom == 1 and screen.center == QPointF(0.5, 0.5)
    finally:
        window.close()
        app.processEvents()


def test_qt_tab_keeps_the_moment_through_a_shorter_version(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = [publish(_movie(tmp_path / f"{name}.mp4", color, seconds), folder)
             for name, color, seconds in (("a", "red", 2), ("b", "blue", 0.5), ("c", "green", 2))]
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.show()
    tab = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        window.select(0)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[0])
        window.step(36 - window.frame)  # 1.5 s: past the end of the 0.5 s version.
        assert _wait(lambda: window.screen.still is not None and window.frame == 36)
        window.event(tab)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[1])
        assert _wait(lambda: window.frame == len(window._times()) - 1)  # The short version shows its end.
        window.event(tab)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        assert _wait(lambda: window.frame == 36), window.frame
        assert abs(window.seek.value() - 1500) <= 1, window.seek.value()

    finally:
        window.close()
        app.processEvents()


def test_qt_compare_shows_versions_side_by_side_at_one_moment(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = [publish(_movie(tmp_path / f"{name}.mp4", color, seconds), folder)
             for name, color, seconds in (("a", "red", 2), ("b", "blue", 0.5), ("c", "green", 2))]
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.resize(900, 600)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        window.step(24 - window.frame)  # 1.0 s
        assert _wait(lambda: window.screen.still is not None)

        # C puts the previous version beside this one; both show the same moment.
        _key(window, Qt.Key.Key_C)
        assert len(window.followers) == 1 and len(window.order) == 2
        short = window.followers[0]
        assert short.item["path"] == paths[1]
        # The 0.5 s version has no frame at 1.0 s: it shows its last frame, marked as ended.
        assert _wait(lambda: short.screen.still is not None and short.screen.note.startswith("ended"))
        assert [s.tag for s in window.order] == ["1  V01", "2  V02"]
        assert window.screen.framed == "#68E09F" and short.screen.framed != window.screen.framed

        # Shift+C adds the remaining version; a frame step moves every picture to the same frame.
        _key(window, Qt.Key.Key_C, Qt.KeyboardModifier.ShiftModifier)
        first = window.followers[1]
        assert first.item["path"] == paths[0] and len(window.order) == 3
        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: first.screen.counter == "F25/48"), first.screen.counter
        assert window.counter.text() == "F25/48"

        # Zoom is shared, so the same detail is compared.
        window.screen.set_zoom(2.0)
        assert all(abs(s.zoom - 2.0) < 1e-6 for s in window.order)
        _key(window, Qt.Key.Key_0)
        assert all(s.zoom == 1.0 for s in window.order)

        # Playing keeps every picture within a couple of frames of the main one.
        window.audio.setMuted(True)
        window.go_to_time(0.2)
        assert _wait(lambda: window.screen.still is not None)
        _key(window, Qt.Key.Key_Space)
        assert _wait(lambda: window.media.position() >= 700)
        assert first.media.playbackState() == first.media.PlaybackState.PlayingState
        assert abs(first.media.position() - window.media.position()) < 200
        _key(window, Qt.Key.Key_Space)

        # 3 focuses the third picture: the main player now plays V00 there; nothing changes place.
        tags = [screen.tag for screen in window.order]
        _key(window, Qt.Key.Key_3)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[0])
        assert window.order[2] is window.screen and [screen.tag for screen in window.order] == tags
        assert first.item["path"] == paths[2]  # The old main version stays in its place, now as a follower.

        # W wipes two pictures; it needs exactly two.
        _key(window, Qt.Key.Key_W)
        assert not window.wiping
        window.close_picture(short.screen)
        _key(window, Qt.Key.Key_W)
        assert window.wiping and window.screen.other is first.screen and first.screen.isHidden()
        _key(window, Qt.Key.Key_W)
        assert not window.wiping and not first.screen.isHidden()

        # C again returns to one picture.
        _key(window, Qt.Key.Key_C)
        assert not window.followers and window.order == [window.screen] and window.screen.tag == ""
    finally:
        window.close()
        app.processEvents()



def test_qt_letter_keys_are_shortcuts_that_qt_matches_on_any_layout(tmp_path):
    from clipflow.interfaces.commands import live_qt

    app = QApplication.instance() or QApplication([])
    window = LiveWindow(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path, poll_ms=100)
    try:
        keys = {(int(k), m) for k, m, _, _ in live_qt.SHORTCUTS}
        for key in (Qt.Key.Key_C, Qt.Key.Key_W, Qt.Key.Key_M, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            assert (int(key), Qt.KeyboardModifier.NoModifier) in keys
        assert (int(Qt.Key.Key_Comma), Qt.KeyboardModifier.ControlModifier) in keys
        assert len(window.shortcuts) == len(live_qt.SHORTCUTS)
        # Player keys pause while a panel owns the keyboard; Ctrl+, and help keep working.
        window.toggle_panel("settings")
        enabled = {shortcut.key().toString(): shortcut.isEnabled() for shortcut, _ in window.shortcuts}
        assert enabled["Ctrl+,"] and enabled["H"] and not enabled["C"] and not enabled["["]
        window.toggle_panel("settings")
        assert all(shortcut.isEnabled() for shortcut, _ in window.shortcuts)
    finally:
        window.close()
        app.processEvents()



def _installed_layouts():
    import ctypes

    user = ctypes.windll.user32
    count = user.GetKeyboardLayoutList(0, None)
    layouts = (ctypes.c_void_p * count)()
    user.GetKeyboardLayoutList(count, layouts)
    return list(layouts)


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows for the Latin layout")
def test_qt_punctuation_keys_are_read_in_the_users_latin_layout():
    from clipflow.interfaces.commands import live_qt

    if live_qt._latin_layout() is None:
        pytest.skip("no Latin keyboard layout installed")

    def press(key, text, vk, scan, mods=Qt.KeyboardModifier.NoModifier):
        return QKeyEvent(QEvent.Type.KeyPress, key, mods, scan, vk, 0, text)

    # The keys right of P type "х" and "ї" on a Ukrainian layout; Windows says what they are in a Latin one.
    assert live_qt.latin_key(press(0x425, "х", 0xDB, 0x1A)) == Qt.Key.Key_BracketLeft
    assert live_qt.latin_key(press(0x407, "ї", 0xDD, 0x1B)) == Qt.Key.Key_BracketRight
    assert live_qt.latin_key(press(0x411, "б", 0xBC, 0x33, Qt.KeyboardModifier.ControlModifier)) == Qt.Key.Key_Comma
    assert live_qt.latin_key(press(0x2E, ".", 0xBF, 0x35, Qt.KeyboardModifier.ShiftModifier)) == Qt.Key.Key_Question
    assert live_qt.latin_key(press(Qt.Key.Key_Left, "", 0x25, 0x4B)) is None  # Arrows need no help.


@pytest.mark.skipif(sys.platform != "win32" or os.environ.get("CLIPFLOW_DESKTOP_TESTS") != "1",
                    reason="opens a real window; set CLIPFLOW_DESKTOP_TESTS=1")
def test_qt_keys_work_on_every_installed_windows_layout(tmp_path):
    """Post real WM_KEYDOWN messages under each installed layout; each key acts exactly once."""
    script = Path(__file__).with_name("live_qt_layouts.py")
    environment = {**os.environ, "QT_QPA_PLATFORM": "windows"}
    result = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True, text=True,
                            env=environment, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MISS" not in result.stdout, result.stdout


def _project_render(root: Path, color: str, clips: list) -> Path:
    root.mkdir(parents=True)
    video = _movie(root / "preview.mp4", color)
    plan = dict(version=1, fps=24, edit=dict(music_path="bed.wav", music_start=0, music_end=2, clips=clips))
    (root / "project.json").write_text(json.dumps(plan))
    (root / "report.json").write_text(json.dumps(dict(output="preview.mp4", start=0, end=48, total=48)))
    return video


def test_qt_d_lists_what_changed_and_marks_the_rail(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    clip = dict(asset_path="a.mp4", source_start=0, source_end=1, timeline_start=0, timeline_end=1, speed=1)
    second = dict(clip, asset_path="b.mp4", source_start=4, source_end=5, timeline_start=1, timeline_end=2)
    publish(_project_render(tmp_path / "one", "red", [clip, second]), folder)
    replaced = dict(second, asset_path="c.mp4", source_start=9, source_end=10)
    latest = publish(_project_render(tmp_path / "two", "blue", [clip, replaced]), folder)
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.resize(900, 600)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        assert _wait(lambda: window.change_rows is not None)
        assert window.seek.changes == []  # Marks appear only while the list is shown.
        _key(window, Qt.Key.Key_D)
        assert not window.change_panel.isHidden()
        assert window.change_panel.list.count() == 1
        assert "b.mp4 4.00s -> c.mp4 9.00s" in window.change_panel.list.item(0).text()
        assert window.seek.changes == [(1.0, 2.0, False)]
        window.change_panel._clicked(window.change_panel.list.item(0))
        assert _wait(lambda: abs(window._times()[window.frame] - 1.0) < 0.05)
        # The first version has nothing before it.
        window.select(0)
        assert _wait(lambda: window.meta is not None and window.change_rows is None and window.seek.changes == [])
        assert _wait(lambda: "first version" in window.change_panel.title.text())
        _key(window, Qt.Key.Key_Escape)
        assert window.change_panel.isHidden()
    finally:
        window.close()
        app.processEvents()


def test_qt_d_compares_pictures_when_no_plan_was_saved(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder)
    latest = publish(_movie(tmp_path / "b.mp4", "blue"), folder)
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.resize(900, 600)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        assert _wait(lambda: window.change_rows is not None, 20)
        _key(window, Qt.Key.Key_D)
        assert "Compared by picture only" in window.change_panel.title.text()
        assert window.change_rows and window.change_rows[0]["area"] == "picture"
        assert window.seek.changes and window.seek.changes[0][0] < 0.2
        assert list(folder.glob(".diff-*.json"))  # Cached for the next time.
    finally:
        window.close()
        app.processEvents()


def test_qt_change_panel_shows_the_agents_words_apart_from_facts():
    from clipflow.interfaces.commands.live_qt_changes import ChangePanel

    app = QApplication.instance() or QApplication([])
    panel = ChangePanel()
    panel.show_reasons([dict(kind="made", stage="color", text="Face reads <now>.", intent="Separate the face."),
                        dict(kind="checked", stage="review", text="Checked 16 frames.", notes=["Soft (F588)"])])
    text = panel.reasons.text()
    assert "why (color)" in text and "Separate the face. &mdash; Face reads &lt;now&gt;." in text
    assert "checked review: Checked 16 frames." in text and "Soft (F588)" in text
    assert not panel.reasons.isHidden() or not panel.isVisible()
    panel.show_reasons([])
    assert panel.reasons.text() == ""
    app.processEvents()


def test_qt_d_lists_the_notes_a_version_answered(tmp_path):
    from clipflow.application import live_feedback
    from clipflow.application.live_media import session_files

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    clip = dict(asset_path="a.mp4", source_start=0, source_end=1, timeline_start=0, timeline_end=1, speed=1)
    second = dict(clip, asset_path="b.mp4", source_start=4, source_end=5, timeline_start=1, timeline_end=2)
    first = publish(_project_render(tmp_path / "one", "red", [clip, second]), folder)
    old = next(iter(session_files(folder)))
    key = live_feedback.add(folder, old, "Harsh cut", 30, 33, 1.25, 1.375, live_feedback.read_navigation(first))
    # A reply before any new version answers nothing yet.
    live_feedback.update(folder, key, 1, "in_progress", "Looking at it")
    assert live_feedback.answered(folder) == {}
    latest = publish(_project_render(tmp_path / "two", "blue", [clip, second]), folder)
    live_feedback.update(folder, key, 2, "addressed", "Softened the cut")
    new = list(session_files(folder))[-1]
    assert live_feedback.answered(folder) == {key: new}
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.resize(900, 600)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        assert _wait(lambda: window.change_panel.answers)
        _key(window, Qt.Key.Key_D)
        row = window.change_panel.list.item(0).text()
        assert "your note" in row and "Harsh cut" in row and "addressed" in row and "Softened the cut" in row
        window.change_panel._clicked(window.change_panel.list.item(0))
        assert _wait(lambda: abs(window._times()[window.frame] - 1.25) < 0.05)
        # The version the note was written on answered nothing.
        window.select(0)
        assert _wait(lambda: window.meta is not None and window.current["path"] == first)
        assert _wait(lambda: not window.change_panel.answers)
    finally:
        window.close()
        app.processEvents()


def test_qt_r_replays_the_agents_decisions_across_versions(tmp_path):
    import sqlite3

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    renders = []
    for name, color in (("one", "red"), ("two", "blue")):
        render = tmp_path / f"output/mcp/{name}/preview.mp4"
        render.parent.mkdir(parents=True)
        _movie(render, color)
        renders.append(render.relative_to(tmp_path).as_posix())
        latest = publish(render, folder)
    first, second = renders
    history = [
        dict(stage="story", outcome="keep", observation="The turn lands at 0.5 s.", before=first, after=first),
        dict(stage="color", outcome="rendered", observation="Warmer faces at 1.25.", before=first, after=second),
        dict(stage="review", outcome="verified", observation="Checked the end.", before=second, after=second),
    ]
    journal = tmp_path / "output/mcp/visual-reviews.sqlite3"
    with sqlite3.connect(journal) as db:
        db.execute("CREATE TABLE edit_runs (run TEXT PRIMARY KEY, state TEXT NOT NULL)")
        db.execute("INSERT INTO edit_runs VALUES (?, ?)", ("1" * 32, json.dumps(dict(history=history))))
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.resize(900, 600)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        _key(window, Qt.Key.Key_R)
        # Opens on the first step about the shown version and goes to the time it names.
        assert _wait(lambda: window.replay_steps and "Replay 2/3" in window.replay_panel.title.text())
        assert _wait(lambda: window.meta is not None and abs(window._times()[window.frame] - 1.25) < 0.05)
        assert abs(window.seek.value() - 1250) < 50
        assert "V01" in window.replay_panel.title.text() and "made this version" in window.replay_panel.title.text()
        assert "Warmer faces" in window.replay_panel.body.text()
        # The left arrow steps back a decision: the player opens its version at the time it names.
        _key(window, Qt.Key.Key_Left)
        assert "Replay 1/3" in window.replay_panel.title.text()
        assert _wait(lambda: window.meta is not None and window.versions.currentIndex() == 0
                     and abs(window._times()[window.frame] - 0.5) < 0.05)
        # Stepping onto the newest version keeps the step's time; "latest" must not open it first.
        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: window.meta is not None and window.versions.currentIndex() == 1
                     and abs(window._times()[window.frame] - 1.25) < 0.05)
        assert window.latest.isChecked()
        _key(window, Qt.Key.Key_Right)
        assert "Replay 3/3" in window.replay_panel.title.text() and "no time named" in window.replay_panel.times.text()
        assert _wait(lambda: window.meta is not None and window.versions.currentIndex() == 1)
        # A named time is a link on its version.
        _key(window, Qt.Key.Key_Left)
        window.replay_panel.picked.emit(1.25)
        assert _wait(lambda: window.meta is not None and abs(window._times()[window.frame] - 1.25) < 0.05)
        _key(window, Qt.Key.Key_Escape)
        assert window.replay_panel.isHidden()
        # Closed, the arrows step frames again.
        frame = window.frame
        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: window.frame == frame + 1)
    finally:
        window.close()
        app.processEvents()


def test_qt_settings_download_runs_detached_and_reports_through_status_files(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    from clipflow.application import download_status, weights_setup

    cached = weights_setup.target("demucs")
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"w" * weights_setup.FILES["demucs"][4])  # Present, so no network is needed.
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder)
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    window.show()
    try:
        _key(window, Qt.Key.Key_Comma, Qt.KeyboardModifier.ControlModifier)
        panel = window.panels["settings"]
        assert _wait(lambda: panel.list.count() > 0)
        panel.download("demucs")
        assert _wait(lambda: panel.message.text() == "Demucs downloaded.", 60), panel.message.text()
        assert download_status.read_all() == {}  # Shown once, then forgotten.

        # Progress written by another process shows on the card, and in the window when the panel is closed.
        download_status._write(download_status._file("demucs"), dict(
            profile="demucs", state="running", done=42, total=100, updated=time.time()))
        panel.result["features"] = [dict(f, state="download", profile="demucs") if f["id"] == "demucs" else f
                                     for f in panel.result["features"]]
        panel.check_downloads()
        cards = [panel.list.itemWidget(panel.list.item(i)) for i in range(panel.list.count())]
        assert any("42%" in child.text() for card in cards if card for child in card.findChildren(QLabel))
        panel.hide()
        panel.check_downloads()
        assert window.status.text() == "Downloading Demucs 42%"
        download_status._write(download_status._file("demucs"), dict(
            profile="demucs", state="failed", reason="network", updated=time.time()))
        panel.check_downloads()
        assert window.status.text() == "Demucs download failed: network."
    finally:
        window.close()
        app.processEvents()
