import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtMultimedia")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from clipflow.live.edits.versions import publish, revision_key
from clipflow.live.review import journal
from clipflow.live.window.main import LiveWindow
from clipflow.live.window.panels.settings import card_id
from clipflow.setup import api_keys

WHY = "A test version for the Live replay."


@pytest.fixture(autouse=True)
def _isolate_credentials(monkeypatch):
    # Hovering over Settings can load credentials before the panel opens.
    monkeypatch.setattr(api_keys, "_keyring", lambda: None)


def _movie(path: Path, color: str, seconds: float = 2) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=160x90:rate=24:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-vf", f"drawbox=c={color}:t=8",
                    "-c:v", "libx264", "-bf", "3", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def _versions(tmp_path, folder, middle=2):
    clips = (("a", "red", 2), ("b", "blue", middle), ("c", "green", 2))
    return [publish(_movie(tmp_path / f"{name}.mp4", color, seconds), folder, why=WHY)
            for name, color, seconds in clips]


@contextmanager
def _live_window(app, tmp_path, folder, *, size=None):
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path, poll_ms=100)
    try:
        if size is not None:
            window.resize(*size)
        window.show()
        yield window
    finally:
        window.close()
        app.processEvents()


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


def test_live_poll_coalesces_and_discards_stale_results(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = LiveWindow(tmp_path, tmp_path / "tmp", base=tmp_path)
    window.project.timer.stop()
    window.project.watcher.blockSignals(True)
    scans, applied = [], []
    gate = threading.Event()

    def scan(folder, viewed):
        scans.append(threading.get_ident())
        assert gate.wait(5)
        return {}

    monkeypatch.setattr(window.project, "read_versions", scan)
    monkeypatch.setattr(window, "show_versions", applied.append)
    try:
        for _ in range(10):
            window.project.poll()
        assert _wait(lambda: len(scans) == 1)
        assert scans[0] != threading.get_ident()
        window.session.viewed = "another-session"
        gate.set()
        assert _wait(lambda: not window.project.scanning)
        assert len(scans) == 2 and applied == [{}]
    finally:
        gate.set()
        window.close()
        app.processEvents()


def test_open_video_from_empty_stage_or_shortcut(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    app = QApplication.instance() or QApplication([])
    source = _movie(tmp_path / "a.mp4", "red")
    choices = []

    def choose(parent, title, folder, filters):
        choices.append(folder)
        return (str(source) if len(choices) == 2 else ""), ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    with _live_window(app, tmp_path, tmp_path / "output/live") as window:
        assert "open" not in window.buttons
        assert window.buttons["save"].toolTip().startswith("Export")
        window.view.clicked.emit()
        window.view.clicked.emit()
        # Playback can start before the open request remembers the chosen folder.
        assert _wait(lambda: window.meta and window.files.open_folder == str(tmp_path))
        window.view.clicked.emit()
        assert choices == ["", ""]
        _key(window, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
        assert choices == ["", "", str(tmp_path)]


def test_qt_player_follows_versions_and_steps_exact_frames(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    first = publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta is not None), window.status.text()
        assert window.versions.count() == 1 and window.meta["count"] == 48
        assert not window.keyboard.handle_key(Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
        assert window.format.text() == "160\u00d790 24fps"

        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: window.view.still is not None)
        assert window.player.frame == 1 and window.counter.text() == "F1/48"
        _key(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        # Shift steps 5% of the clip: two of these 48 frames.
        assert _wait(lambda: window.player.frame == 3 and window.player.media.position() == round(3 / 24 * 1000))
        _key(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
        assert window.player.frame == 27
        _key(window, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
        assert window.player.frame == 25 and window.clock.text() == "00:00:01:01"
        _key(window, Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier)
        _key(window, Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier)
        assert window.player.frame == 0

        # A new render becomes current while "latest" is on and opens at the same moment.
        _key(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
        assert _wait(lambda: window.player.media.position() == 1000)
        time.sleep(0.05)
        second = publish(_movie(tmp_path / "b.mp4", "blue"), folder, why=WHY)
        assert _wait(lambda: window.versions.count() == 2 and window.meta is not None
                     and window.current["path"] == second)
        assert window.versions.currentText().startswith("V02")
        assert abs(window.player.at - 1.0) < 0.05

        _key(window, Qt.Key.Key_PageUp)
        assert window.current["path"] == first and not window.latest.isChecked()

        (folder / ".session.json").write_text(json.dumps(dict(title="Cut", message="Rendering", previous=[])))
        assert _wait(lambda: window.task.text() == "> Cut / Rendering")
        (folder / ".session.json").write_text(json.dumps(dict(title="Cut", message="Rendering", previous=[],
                                                              phrase="Make every cut count.")))
        assert _wait(lambda: window.task.text() == "> Cut / Make every cut count.")
        assert window.task.toolTip() == "Rendering"

        # The question-mark button and F1 open the help panel; Esc and F1 close it.
        window.buttons["help"].click()
        assert window.panels["help"].isVisible() and window.buttons["help"].styleSheet()
        _key(window.panels["help"], Qt.Key.Key_Escape)
        assert not window.panels["help"].isVisible() and "transparent" in window.buttons["help"].styleSheet()
        _key(window, Qt.Key.Key_F1)
        assert window.panels["help"].isVisible()
        _key(window, Qt.Key.Key_F1)
        assert not window.panels["help"].isVisible()
        window.mute.click()
        assert window.player.audio.isMuted()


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
    publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    publish(_movie(tmp_path / "b.mp4", "blue"), tmp_path / "output/second/output/live", why=WHY)
    publish(_movie(tmp_path / "c.mp4", "green"), tmp_path / "output/second/output/live", why=WHY)
    module = tmp_path / ".clipflow-library/audio-effects/room.py"
    module.parent.mkdir(parents=True)
    module.write_text("raise AssertionError")
    (tmp_path / "mine/sfxs").mkdir(parents=True)
    soundfile.write(str(tmp_path / "mine/sfxs/hit.wav"), np.zeros(2205), 22050)
    tone = np.sin(np.arange(22050 * 2) / 22050 * 2 * np.pi * 330) * 0.3
    (tmp_path / "edit").mkdir()
    soundfile.write(str(tmp_path / "edit/song.flac"), tone, 22050)
    (tmp_path / "mine/overlays").mkdir()
    glow = np.zeros((90, 160, 4), np.uint8)
    glow[20:70, 40:120] = (40, 200, 255, 200)
    cv2.imwrite(str(tmp_path / "mine/overlays/glow.png"), glow)
    _movie(tmp_path / "mine/overlays/leak.mp4", "white")
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta is not None)
        assert all(not button.icon().isNull() for button in window.buttons.values())
        assert not window.panels.made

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
        # General opens first, then Editing, Models and Services; a program keeps its path behind "Change location".

        def shown():
            return [settings_panel.list.item(i).data(Qt.ItemDataRole.UserRole)
                    for i in range(settings_panel.list.count())]
        assert _wait(lambda: settings_panel.selected_id() == "CLIPFLOW_DATA_DIR")
        settings_panel.nav.setCurrentRow(3)
        assert _wait(lambda: settings_panel.list.count() == 11)
        cards = [c for c in shown() if c and c["kind"] == "feature"]
        assert "installed" in settings_panel.space.text() and "total" in settings_panel.space.text()
        assert settings_panel.nav.count() == 6
        assert "capcut" not in {c["id"] for c in cards}
        from clipflow.live.window.ui.icons import ART
        assert not [f["id"] for f in settings_panel.result["features"] if (f["keys"] or [f["id"]])[0] not in ART]
        assert [c["label"] for c in cards][:2] == ["Whisper", "CLAP"]
        assert not {"titles", "scenes", "openverse"} & {c["id"] for c in cards}
        settings_panel.nav.setCurrentRow(4)  # Services: Blender and HyperFrames, Openverse and the API keys.
        assert settings_panel.list.count() == 6 + len(api_keys.KEYS)
        titles = next(i for i, c in enumerate(shown()) if c and c.get("id") == "titles")
        settings_panel.list.setCurrentRow(titles)
        assert not settings_panel.detail.part.isHidden() and settings_panel.detail.part.count() == 2  # Node.js and HyperFrames
        widths = set()
        for index in range(settings_panel.list.count()):  # A long path never squeezes the list.
            settings_panel.list.setCurrentRow(index)
            QTest.qWait(10)
            widths.add(settings_panel.list.width())
        assert len(widths) == 1
        settings_panel.nav.setCurrentRow(3)
        ready = next((i for i, c in enumerate(shown()) if c["state"] == "ready" and c["keys"]), None)
        if ready is not None:
            settings_panel.list.setCurrentRow(ready)
            assert settings_panel.detail.value.isHidden() and settings_panel.detail.change.isHidden()
        program = dict(next(c for c in cards if c["id"] == "sound_search"), state="ready", note="")
        for group, hidden in (("local", True), ("tool", False)):
            settings_panel.detail._show_feature(dict(program, group=group))
            assert settings_panel.detail.change.isHidden() == hidden and settings_panel.detail.value.isHidden()
        settings_panel.detail.change.click()
        assert not settings_panel.detail.value.isHidden() and settings_panel.detail.change.isHidden()
        settings_panel.nav.setCurrentRow(1)  # Editing: each default is picked from a list and saved at once.
        assert [c["key"] for c in shown() if c] == [
            "CLIPFLOW_RESOLUTION", "CLIPFLOW_FPS", "CLIPFLOW_VIDEO_CRF", "CLIPFLOW_PREVIEW_QUALITY", "CLIPFLOW_EXPORT_DIR"]
        settings_panel.list.setCurrentRow(2)
        assert not settings_panel.detail.choice.isHidden() and settings_panel.detail.value.isHidden()
        assert settings_panel.detail.choice.currentData() == "" and settings_panel.detail.state.text() == "Default"
        settings_panel.detail.choice.setCurrentIndex(1)
        settings_panel.detail.choice.activated.emit(1)
        assert _wait(lambda: settings_panel.detail.message.text() == "Saved Export quality."), settings_panel.detail.message.text()
        assert settings_panel.detail.choice.currentData() == "17" and settings_panel.detail.state.text() == "Your choice"
        settings_panel.detail.choice.setEditText("52")
        settings_panel.detail.choice_save.click()
        assert _wait(lambda: "from 0 to 51" in settings_panel.detail.message.text()), settings_panel.detail.message.text()
        settings_panel.detail.choice.setEditText("19")
        QTest.keyClick(settings_panel.detail.choice.lineEdit(), Qt.Key.Key_Return)
        assert _wait(lambda: settings_panel.detail.choice.currentText() == "19"), settings_panel.detail.message.text()
        settings_panel.list.setCurrentRow(3)
        assert not settings_panel.detail.choice.isEditable() and settings_panel.detail.hint.isHidden()
        settings_panel.nav.setCurrentRow(0)  # General: folders and startup.

        def card_keys():
            return [(row or {}).get("key") for row in shown()]

        assert card_keys() == [
            "CLIPFLOW_DATA_DIR", "CLIPFLOW_PROJECT_DIR", "CLIPFLOW_OPEN_LIVE",
        ]
        assert settings_panel.detail.choice.isHidden() and not settings_panel.detail.value.isHidden()
        assert settings_panel.selected_id() == "CLIPFLOW_DATA_DIR"
        assert not settings_panel.detail.art.pixmap().isNull() and settings_panel.detail.change.isHidden()
        settings_panel.save("relative/path")
        assert _wait(lambda: settings_panel.detail.message.text().startswith("Use a full path")), settings_panel.detail.message.text()
        settings_panel.save(str(tmp_path / "data"))
        assert _wait(lambda: settings_panel.detail.message.text() == "Saved Global folder."), settings_panel.detail.message.text()
        assert settings_panel.selected_id() == "CLIPFLOW_DATA_DIR"

        # Online services keep API keys out of settings.json and never show them back.
        settings_panel.nav.setCurrentRow(4)
        settings_panel.list.setCurrentRow(next(i for i, c in enumerate(shown()) if c and c["kind"] == "api_key"))
        assert settings_panel.selected_id() == "PIXABAY_API_KEY" and not settings_panel.detail.secret.isHidden()
        settings_panel.detail.secret.setText("pixabay-test-7777")
        settings_panel.save_key()
        assert _wait(lambda: settings_panel.detail.message.text().startswith("Saved."))
        assert settings_panel.detail.secret.text() == "" and "\u20267777" in settings_panel.detail.state.text()
        assert not settings_panel.detail.test.isHidden()
        monkeypatch.setattr(api_keys, "check", lambda key: "Verified" if key == "PIXABAY_API_KEY" else "Unexpected")
        settings_panel.detail.test.click()
        assert _wait(lambda: settings_panel.detail.message.text() == "Pixabay - Verified")
        assert "pixabay-test" not in (tmp_path / "settings.json").read_text()
        settings_panel.save_key(remove=True)
        assert _wait(lambda: settings_panel.detail.message.text() == "Removed.")
        assert not (tmp_path / "secrets.json").exists()
        assert json.loads((tmp_path / "settings.json").read_text())["CLIPFLOW_DATA_DIR"] == str(tmp_path / "data")

        settings_panel.nav.setCurrentRow(0)
        settings_panel.list.setCurrentRow(card_keys().index("CLIPFLOW_PROJECT_DIR"))
        settings_panel.save(str(tmp_path / "missing"))
        assert _wait(lambda: "does not exist" in settings_panel.detail.message.text()) and not (tmp_path / "missing").exists()
        (tmp_path / "data").mkdir(exist_ok=True)
        settings_panel.save(str(tmp_path / "mine"))
        assert _wait(lambda: settings_panel.detail.message.text() == "Saved Project folder."), settings_panel.detail.message.text()
        assert "CLIPFLOW_DATA_DIR" in set(card_keys())
        # Agent Memory lists the rules, opens their file and switches off without losing them.
        (tmp_path / "data/memory.md").write_text("- Grade <b>every</b> shot.\n")
        settings_panel.open()
        settings_panel.nav.setCurrentRow(0)
        assert _wait(lambda: settings_panel.space.text().startswith("Storage used"))
        settings_panel.nav.setCurrentRow(2)
        assert {"system:codex", "system:claude", "system:gemini"} <= set(card_keys())
        settings_panel.list.setCurrentRow(card_keys().index("CLIPFLOW_MEMORY"))
        assert _wait(lambda: settings_panel.detail.purpose.text() == "\u2022 Grade <b>every</b> shot.")
        assert settings_panel.detail.state.text() == "On" and settings_panel.detail.value.isHidden()
        opened = []
        settings_module = sys.modules[type(settings_panel).__module__]
        with monkeypatch.context() as patch:
            patch.setattr(settings_module, "open_text", lambda path: opened.append(path) or True)
            settings_panel.detail.action.click()
            assert _wait(lambda: opened) and Path(opened[0]) == tmp_path / "data/memory.md"
        for word in ("off", "on"):
            settings_panel.detail.toggle.click()
            assert _wait(lambda word=word: settings_panel.detail.message.text() == f"Agent Memory is {word}."), settings_panel.detail.message.text()
            assert settings_panel.detail.state.text() == word.capitalize() and settings_panel.selected_id() == "CLIPFLOW_MEMORY"
            assert "every" in settings_panel.detail.purpose.text()

        _key(window, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
        library = window.panels["library"]
        preview = library.preview
        monkeypatch.setattr(library.session.library.meaning, "search", lambda category, query: ["fx:glow"])
        assert library.category == "media"
        library.choose("visual")
        assert _wait(lambda: library.list.count() > 10)

        # Effects loop on the built-in clip; one click shows the plain clip at the same frame.
        assert _wait(lambda: preview.mode == "clip" and preview.playing(), 30)
        assert preview.effect.isVisible()
        start = preview.clip_frame
        assert _wait(lambda: preview.clip_frame != start)
        preview.toggle_play()
        held = preview.clip_frame
        preview.effect.click()
        assert preview.effect.text() == "effect off" and preview.clip_frame == held
        preview.seek.setValue(5)
        preview.seek.sliderMoved.emit(5)
        assert preview.clip_frame == 5

        # A search lists the names it matches, then the closest by meaning in front.
        library.filter.setText("soft light")
        assert _wait(lambda: library.list.count() and library.item and library.item["key"] == "fx:glow")

        # Sounds and music play with a waveform and a position bar; Media lists what the agent opened.
        journal.begin(Path(window.current["path"]).parent, "1", "prepare_audio.lines", dict(video="a.mp4", path="edit/song.flac"), time.time())
        library.choose("audio")
        assert _wait(lambda: preview.mode == "audio" and preview.player.source().fileName() == "hit.wav")
        assert preview.play.isVisible() and not preview.effect.isVisible() and preview.seek.isVisible()
        library.choose("media")
        assert _wait(lambda: library.list.count() == 2)  # The song, then the only video.
        library.list.setCurrentRow(1)
        assert _wait(lambda: preview.mode == "video")
        assert _wait(lambda: Path(library.list.item(1).data(Qt.ItemDataRole.UserRole).get("thumb") or "").is_file())
        assert library.group.isHidden()
        library.filter.setText("song")
        assert _wait(lambda: preview.mode == "audio" and preview.player.source().fileName() == "song.flac")
        preview.toggle_play()
        assert _wait(lambda: preview.player.position() > 0 and "/" in preview.clock.text())
        preview.toggle_play()
        assert not preview.playing()

        # Overlays play over the clip: PNG with alpha, opaque video with screen blending.
        library.choose("visual")
        assert _wait(lambda: library.group.findText("Overlays") >= 0)
        library.group.setCurrentText("Overlays")
        assert _wait(lambda: library.list.count() == 2)
        for row, kind in enumerate(("glow", "leak")):
            library.list.setCurrentRow(row)
            assert _wait(lambda k=kind: library.item["title"] == k and preview.mode == "clip"
                         and preview.clip["key"] == library.item["key"], 30), kind
            assert preview.effect.text() == "overlay on"
            plain, treated = preview.clip["plain"], preview.clip["treated"]
            assert any(not np.array_equal(a, b) for a, b in zip(plain, treated)), kind

        _key(library, Qt.Key.Key_Escape)
        assert library.isHidden() and not preview.playing()

        # A result of the agent's search opens in the Library, and can be attached to a note.
        window.show_in_library("audio", "hit", library.session.library.assets.listing("sounds")[0]["reference"])
        assert _wait(lambda: library.item and library.item["title"] == "hit")
        library.take.click()
        panel = window.note_panel
        assert library.isHidden() and panel.writing and len(panel.attached) == 1
        panel.comment.setText("Softer")
        panel.library.click()  # A second item joins the same note; the written words stay.
        assert not library.isHidden()
        library.show_item("visual", "glow", "fx:glow")
        assert _wait(lambda: library.item and library.item["key"] == "fx:glow")
        library.take.click()
        assert len(panel.attached) == 2 and panel.comment.text() == "Softer"
        panel.attached[1][0].click()
        words = panel.words()
        assert words.startswith("Softer [Use this sound here: hit (project:") and words.endswith("sfxs/hit.wav)]")
        panel.library.click()
        library.show_item("audio_effects", "Reverb", "afx:reverb")
        assert _wait(lambda: library.item and library.item["key"] == "afx:reverb" and library.preview.mode == "audio")
        library.show_item("audio_effects", "room", "audio:project:room.py")
        assert _wait(lambda: library.item and library.item["key"] == "audio:project:room.py")
        library.take.click()
        words += f" [Apply this audio effect here: room ({module})]"
        assert panel.words() == words
        panel.save_button.click()
        assert _wait(lambda: [note["text"] for note in window.note_panel.every] == [words]) and not panel.attached
        window.note_panel.close_notes()

        native = window.winId()
        for on in (True, False):
            _key(window, Qt.Key.Key_T, Qt.KeyboardModifier.ControlModifier)
            assert bool(window.windowHandle().flags() & Qt.WindowType.WindowStaysOnTopHint) == on
            assert window.winId() == native and window.isVisible()  # A replaced window would lose the keyboard.
            assert window.windowTitle() == ("ClipFlow - on top" if on else "ClipFlow")


def test_qt_review_keys_notes_range_loop_compare_and_open(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    first = publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    second = publish(_movie(tmp_path / "b.mp4", "blue"), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta is not None and window.current["path"] == second)

        # The version list opens above its box, toward the picture, never off the window bottom.
        window.versions.showPopup()
        popup = window.versions.view().window()
        assert popup.isVisible()
        assert popup.geometry().bottom() <= window.versions.mapToGlobal(QPoint(0, 0)).y()
        window.versions.hidePopup()

        # [ and ] mark a range, M writes a note for it and Enter saves.
        window.player.step(10 - window.player.frame)
        _key(window, Qt.Key.Key_BracketLeft)
        window.player.step(20 - window.player.frame)
        _key(window, Qt.Key.Key_BracketRight)
        assert window.player.range == [10, 20] and window.seek.range[0] is not None
        _key(window, Qt.Key.Key_M)
        assert window.note_panel.writing and window.note_panel.title.text() == "V02  F10-20"
        _key(window, Qt.Key.Key_Space)  # Keys go to the comment box, not to playback.
        assert window.player.media.playbackState() != window.player.media.PlaybackState.PlayingState
        window.note_panel.comment.setText("Hold the blue frame longer")
        window.note_panel.comment.returnPressed.emit()
        assert _wait(lambda: window.note_panel.isHidden() and len(window.note_panel.every) == 1)
        assert window.notes.text() == "notes 1" and window.seek.notes

        # Up/Down jump between notes and open the list; resolve only by the user.
        _key(window, Qt.Key.Key_End)
        assert window.player.frame == 47
        _key(window, Qt.Key.Key_Up)
        assert _wait(lambda: window.player.frame == 10) and not window.note_panel.isHidden()
        assert window.note_panel.title.text() == "pending  /  original"
        window.note_panel.decision.click()
        assert _wait(lambda: window.note_panel.every[0]["status"] == "resolved")
        # A resolved note leaves the list and the rail; "resolved 1" brings it back to reopen it.
        panel = window.note_panel
        assert window.notes.text() == "notes 0" and panel.list.count() == 0 and not window.seek.notes
        assert panel.title.text().startswith("All notes are resolved") and not panel.decision.isEnabled()
        assert panel.finished.isVisible() and panel.finished.text() == "resolved 1"
        panel.finished.click()
        assert panel.list.count() == 1 and window.seek.notes and panel.decision.text() == "reopen"
        panel.finished.click()
        _key(window, Qt.Key.Key_N)
        assert window.note_panel.isHidden()

        # L loops the range; Tab walks the versions round (V02 -> V01 -> V02) and carries the range.
        _key(window, Qt.Key.Key_L)
        assert window.player.looping and window.loop.accessibleName() == "Stop looping"
        window.event(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier))
        assert _wait(lambda: window.current["path"] == first and window.meta is not None)
        assert window.player.range == [10, 20] and window.player.looping
        window.event(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier))
        assert _wait(lambda: window.current["path"] == second and window.meta is not None)
        window.event(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier))
        assert _wait(lambda: window.current["path"] == first and window.meta is not None)
        _key(window, Qt.Key.Key_Escape)
        assert window.player.range == [None, None] and not window.player.looping
        assert window.loop.toolTip() == "Loop the [ ] range (L)"

        # The other note was written on V02; from V01 it shows only as a mapped or missing match.
        _key(window, Qt.Key.Key_N)
        panel.finished.click()
        assert window.note_panel.title.text().endswith("written on V02")
        assert not panel.compare_button.isEnabled()  # Nothing newer than V02 exists yet.
        # Metadata can arrive before Qt finishes loading the previous playing version.
        window.player.opening = (416, True)
        window.note_panel.original_button.click()
        assert not window.player.playing()
        assert _wait(lambda: window.current["path"] == second and window.meta is not None and window.player.frame == 10), (window.current["path"].name, window.meta is not None, window.player.frame, window.note_panel.note())
        _key(window, Qt.Key.Key_Escape)

        # Ctrl+O and drag and drop open a video as a new V01.
        window.files.open(str(_movie(tmp_path / "c.mp4", "green")), confirm=False)
        assert _wait(lambda: window.versions.count() == 1 and window.meta is not None, 30)


def test_playback_repeats_the_whole_video_and_a_range_at_its_end(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red", 1), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        player, seen = window.player, []
        player.media.positionChanged.connect(seen.append)

        def wraps():
            return [after for before, after in zip(seen, seen[1:]) if before > 700 and after < before - 200]

        assert _wait(lambda: window.meta is not None and player.opening is None)
        player.restart_play()
        assert _wait(lambda: len(wraps()) >= 2)
        assert player.playing() and min(wraps()) < 200

        # The range ends on the last frame, so playback returns to frame 12 and not to the beginning.
        player.range = [12, 23]
        player.toggle_loop()
        assert _wait(lambda: player.frame >= 12)
        seen.clear()
        assert _wait(lambda: len(wraps()) >= 2)
        assert player.playing() and min(wraps()) >= 400

        player.media.pause()
        seen.clear()
        assert not _wait(lambda: player.playing(), 0.5)


def test_qt_save_copies_the_version_on_screen(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    first = publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    publish(_movie(tmp_path / "b.mp4", "blue"), folder, why=WHY)
    (folder / ".session.json").write_text(json.dumps(dict(title="Night / 10s", previous=[])))
    with _live_window(app, tmp_path, folder) as window:
        target, asked = tmp_path / "saved" / "mine.mp4", []
        target.parent.mkdir()
        assert _wait(lambda: window.meta is not None and window.versions.count() == 2)
        _key(window, Qt.Key.Key_PageUp)
        assert _wait(lambda: window.meta is not None and window.current["path"] == first)

        monkeypatch.setattr(window.files, "ask_target", lambda name: asked.append(name) or "")
        _key(window, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        assert asked == ["Night 10s V01.mp4"] and not list(target.parent.iterdir())

        # A copy among the versions would appear as a new one.
        monkeypatch.setattr(window.files, "ask_target", lambda name: str(folder / name))
        window.buttons["save"].click()
        assert _wait(lambda: window.status.text().startswith("Choose another folder")) and window.versions.count() == 2

        target.write_bytes(b"older file")
        monkeypatch.setattr(window.files, "ask_target", lambda name: str(target))
        window.buttons["save"].click()
        assert _wait(lambda: window.status.text().startswith("Saved") and "mine.mp4" in window.status.text())
        assert target.read_bytes() == first.read_bytes() and list(target.parent.iterdir()) == [target]


def test_qt_a_picked_size_waits_for_the_next_version(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta is not None)
        actions = {action.text(): action for action in window.formats.menu().actions() if action.text()}
        assert "3840\u00d72160  4K" in actions and "1080\u00d71920  vertical" in actions
        actions["1280\u00d7720  720p"].trigger()
        assert _wait(lambda: window.format.text() == "160\u00d790 \u2192 1280\u00d7720 24fps")
        assert "Ask the agent to continue" in window.status.text() and window.notes.text() == "notes 0"

        window.formats.pick(size=(1080, 1920))  # Another shape is work for the agent, so it shows among the notes.
        assert _wait(lambda: window.notes.text() == "notes 1")
        assert "Reframe every shot" in window.note_panel.every[0]["text"]

        # New edit defaults are independent of this version.
        app.sendEvent(window.buttons["settings"], QEvent(QEvent.Type.Enter))
        panel = window.panels["settings"]
        assert _wait(lambda: panel.result, 30)  # Read before the first look, so the cards are there at once.
        _key(window, Qt.Key.Key_Comma, Qt.KeyboardModifier.ControlModifier)
        panel.nav.setCurrentRow(1)
        assert panel.selected_id() == "CLIPFLOW_RESOLUTION"
        assert panel.detail.choice.currentData() != "1080\u00d71920"
        panel.list.setCurrentRow(1)
        assert panel.selected_id() == "CLIPFLOW_FPS"
        window.panels.toggle("settings")
        assert "1080\u00d71920" in window.format.text()
        window.formats.pick(size=(1280, 720))
        assert _wait(lambda: window.format.text() == "160\u00d790 \u2192 1280\u00d7720 24fps")
        assert _wait(lambda: window.notes.text() == "notes 0")
        window.formats.pick(size=(160, 90))
        assert _wait(lambda: window.format.text() == "160\u00d790 24fps")
        window.formats.pick(fps=60)
        assert _wait(lambda: window.format.text() == "160\u00d790 24 \u2192 60fps")
        assert "60fps" in window.status.text()
        window.formats.pick(fps=24)
        assert _wait(lambda: window.format.text() == "160\u00d790 24fps")

        window.formats.pick(size=(160, 90))  # What the edit already is needs no new version.
        assert _wait(lambda: window.format.text() == "160\u00d790 24fps" and window.notes.text() == "notes 0")


def test_qt_compare_shows_versions_side_by_side_at_one_moment(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = _versions(tmp_path, folder, middle=0.5)
    with _live_window(app, tmp_path, folder, size=(900, 600)) as window:
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        window.player.step(24 - window.player.frame)  # 1.0 s
        assert _wait(lambda: window.view.still is not None)

        # C puts the previous version beside this one; both show the same moment.
        _key(window, Qt.Key.Key_C)
        assert len(window.comparison.followers) == 1 and len(window.comparison.order) == 2
        short = window.comparison.followers[0]
        assert short.item["path"] == paths[1]
        # The 0.5 s version has no frame at 1.0 s: it shows its last frame, marked as ended.
        assert _wait(lambda: short.view.still is not None and short.view.note.startswith("ended"))
        assert [s.tag for s in window.comparison.order] == ["1  V02", "2  V03"]
        assert window.view.framed == "#68E09F" and short.view.framed != window.view.framed

        # Shift+C adds the remaining version; a frame step moves every picture to the same frame.
        _key(window, Qt.Key.Key_C, Qt.KeyboardModifier.ShiftModifier)
        first = window.comparison.followers[1]
        assert first.item["path"] == paths[0] and len(window.comparison.order) == 3
        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: first.view.counter == "F25/48"), first.view.counter
        assert window.counter.text() == "F25/48"

        # Zoom is shared, so the same detail is compared.
        window.view.set_zoom(2.0)
        assert all(abs(s.zoom - 2.0) < 1e-6 for s in window.comparison.order)
        _key(window, Qt.Key.Key_0)
        assert all(s.zoom == 1.0 for s in window.comparison.order)

        # Playing keeps every picture within a couple of frames of the main one.
        window.player.audio.setMuted(True)
        window.player.go_to_time(0.2)
        assert _wait(lambda: window.view.still is not None)
        _key(window, Qt.Key.Key_Space)
        assert _wait(lambda: window.player.media.position() >= 700)
        assert first.media.playbackState() == first.media.PlaybackState.PlayingState
        assert abs(first.media.position() - window.player.media.position()) < 200
        _key(window, Qt.Key.Key_Space)

        # 3 focuses the third picture: the main player now plays V01 there; nothing changes place.
        tags = [screen.tag for screen in window.comparison.order]
        _key(window, Qt.Key.Key_3)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[0])
        assert window.comparison.order[2] is window.view and [screen.tag for screen in window.comparison.order] == tags
        assert first.item["path"] == paths[2]  # The old main version stays in its place, now as a follower.

        # W wipes two pictures; it needs exactly two.
        _key(window, Qt.Key.Key_W)
        assert not window.comparison.wiping
        window.comparison.close(short.view)
        _key(window, Qt.Key.Key_W)
        assert window.comparison.wiping and window.view.other is first.view and first.view.isHidden()
        _key(window, Qt.Key.Key_W)
        assert not window.comparison.wiping and not first.view.isHidden()

        # C again returns to one picture.
        _key(window, Qt.Key.Key_C)
        assert not window.comparison.followers and window.comparison.order == [window.view] and window.view.tag == ""


def test_qt_letter_keys_are_shortcuts_that_qt_matches_on_any_layout(tmp_path):
    from clipflow.live.window.keyboard import SHORTCUTS

    app = QApplication.instance() or QApplication([])
    window = LiveWindow(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path, poll_ms=100)
    try:
        keys = {(int(k), m) for k, m, _, _ in SHORTCUTS}
        for key in (Qt.Key.Key_C, Qt.Key.Key_W, Qt.Key.Key_M, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            assert (int(key), Qt.KeyboardModifier.NoModifier) in keys
        assert (int(Qt.Key.Key_Comma), Qt.KeyboardModifier.ControlModifier) in keys
        assert len(window.keyboard.shortcuts) == len(SHORTCUTS)
        # Player keys pause while a panel owns the keyboard; Ctrl+, and help keep working.
        window.panels.toggle("settings")
        enabled = {shortcut.key().toString(): shortcut.isEnabled() for shortcut, _ in window.keyboard.shortcuts}
        assert "K" not in enabled and "Shift+K" not in enabled
        assert enabled["Ctrl+,"] and enabled["H"] and not enabled["C"] and not enabled["["]
        window.panels.toggle("settings")
        assert all(shortcut.isEnabled() for shortcut, _ in window.keyboard.shortcuts)
    finally:
        window.close()
        app.processEvents()


def test_qt_d_lists_what_changed_and_marks_the_rail(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "one.mp4", "red"), folder, why=WHY)
    changed = tmp_path / "two.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "one.mp4"), "-vf",
                    "drawbox=c=blue:t=fill:enable='gte(t,1)'", "-c:v", "libx264", str(changed)], check=True)
    latest = publish(changed, folder, why=WHY)
    with _live_window(app, tmp_path, folder, size=(900, 600)) as window:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        assert _wait(lambda: window.change_panel.changes is not None)
        assert window.seek.changes == []  # Marks appear only while the list is shown.
        _key(window, Qt.Key.Key_D)
        assert not window.change_panel.isHidden()
        assert _wait(lambda: window.change_panel.list.count() == 3)  # Both versions and one change.
        assert "1.00s" in window.change_panel.list.item(2).text()
        (first, last), = window.seek.changes
        assert abs(first - 1) < 0.1 and abs(last - 2) < 0.1
        window.change_panel._clicked(window.change_panel.list.item(2))
        assert _wait(lambda: abs(window.player.frame_times()[window.player.frame] - 1.0) < 0.05)
        # The first version has nothing before it.
        window.select(0)
        assert _wait(lambda: window.meta is not None and window.change_panel.changes is None and window.seek.changes == [])
        assert _wait(lambda: "first version" in window.change_panel.title.text())
        _key(window, Qt.Key.Key_Escape)
        assert window.change_panel.isHidden()


def test_qt_settings_download_runs_detached_and_reports_through_status_files(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CLIPFLOW_ENHANCEMENT_DIR", raising=False)
    from clipflow.core.files import write_json_atomic
    from clipflow.picture.rendering.enhance.enhancement import WEIGHTS
    from clipflow.setup import downloads as download_status

    cached = tmp_path / "data/models/enhancement/anime.onnx"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"w" * WEIGHTS["anime"][1])  # Present, so no network is needed.
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        _key(window, Qt.Key.Key_Comma, Qt.KeyboardModifier.ControlModifier)
        panel = window.panels["settings"]
        assert _wait(lambda: panel.list.count() > 0)
        panel.nav.setCurrentRow(3)  # Models
        assert _wait(lambda: "features" in panel.result)
        panel.start_download("upscale_anime")
        assert _wait(lambda: panel.detail.message.text() == "AnimeVideo v3 downloaded.", 60), panel.detail.message.text()
        assert download_status.read_all() == {}  # Shown once, then forgotten.

        # Removal asks first, then deletes only this model.
        monkeypatch.chdir(tmp_path)
        neighbour = cached.with_name("general.pth")
        neighbour.write_bytes(b"w")

        def select():
            ids = [card_id(panel.list.item(i)) for i in range(panel.list.count())]
            panel.list.setCurrentRow(ids.index("upscale_anime"))
            return panel.item()
        assert _wait(lambda: select()["state"] != "download")
        if select()["state"] == "ready":
            panel.detail.remove_button.click()
            assert "plain upscaling" in panel.detail.warning.text() and panel.detail.confirm.text() == "Remove 3 MB"
            panel.detail.keep.click()
            assert cached.is_file() and panel.detail.warning.isHidden() and not panel.detail.remove_button.isHidden()
            panel.detail.remove_button.click()
            panel.detail.confirm.click()
            assert _wait(lambda: panel.detail.message.text() == "Removed AnimeVideo v3. 3 MB freed."), panel.detail.message.text()
            assert not cached.exists() and neighbour.is_file()
            assert panel.item()["state"] == "download" and panel.detail.remove_button.isHidden()

        # Progress written by another process shows on the card, and in the window when the panel is closed.
        write_json_atomic(download_status._file("upscale_anime"), dict(
            profile="upscale_anime", state="running", done=42, total=100, updated=time.time()))
        panel.result["features"] = [dict(f, state="download", profile="upscale_anime") if f["id"] == "upscale_anime" else f
                                     for f in panel.result["features"]]
        panel.check_downloads()
        cards = [panel.list.itemWidget(panel.list.item(i)) for i in range(panel.list.count())]
        assert any("42%" in child.text() for card in cards if card for child in card.findChildren(QLabel))
        panel.hide()
        panel.check_downloads()
        assert window.status.text() == "Downloading AnimeVideo v3 42%"
        write_json_atomic(download_status._file("upscale_anime"), dict(
            profile="upscale_anime", state="failed", reason="network", updated=time.time()))
        panel.check_downloads()
        assert window.status.text() == "AnimeVideo v3 download failed: network."


def test_changes_groups_agent_actions_under_their_version(tmp_path):
    from clipflow.live.review import journal

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)

    def act(call, route, options, phase="done", **ending):
        journal.begin(folder, call, route, options, time.time())
        if phase != "started":
            journal.finish(folder, call, phase, 4200, **ending)

    act("one", "prepare_audio.lines", dict(video="a.mp4"))
    with _live_window(app, tmp_path, folder) as window:
        panel = window.change_panel

        def lines():
            return [panel.list.item(i).text().strip() for i in range(panel.list.count())]

        def click(text):
            panel._clicked(panel.list.item(next(i for i, line in enumerate(lines()) if text in line)))

        _key(window, Qt.Key.Key_D)  # Work shows before the first version exists.
        assert _wait(lambda: len(lines()) == 1 and "MCP" in lines()[0]), lines()
        first = publish(_movie(tmp_path / "a.mp4", "red"), folder, why="The first cut of this test.")
        act("two", "edit_visuals.prepare_video", {}, "failed", error="No source")
        act("three", "edit_visuals.prepare_video", {})
        second = publish(_movie(tmp_path / "b.mp4", "blue"), folder, why="A second version of this test.")
        assert _wait(lambda: window.meta is not None and window.current["path"] == second)
        assert _wait(lambda: len([line for line in lines() if "agent action" in line]) == 2), lines()
        assert "V01" in lines()[0] and "V02" in lines()[2] and "A second version" in lines()[2]
        folded = next(line for line in lines() if "2 agent actions" in line)
        assert "8 s" in folded and "1 not successful" in folded and not any("No source" in line for line in lines())
        click("2 agent actions")
        assert any("failed" in line and "No source" in line for line in lines())
        # A running call appears by itself, then turns into its result.
        act("four", "prepare_audio.separate", dict(path="a.mp4", start=1, end=2), "started")
        assert _wait(lambda: panel.status.text() == "1 running" and "Separated voice from background" in lines()[-1]), lines()
        journal.finish(folder, "four", "done", 4200, version=revision_key(first))
        assert _wait(lambda: not panel.status.text() and "Since V02" in lines()[-2]), lines()
        assert any("No source" in line for line in lines())  # Groups stay unfolded while the list refreshes.
        click("Separated voice from background")
        assert _wait(lambda: window.meta is not None and window.current["path"] == first and window.player.frame == 24)
        click("V02")
        assert _wait(lambda: window.meta is not None and window.current["path"] == second)
        _key(window, Qt.Key.Key_Escape)
        assert panel.isHidden()


def test_qt_note_keeps_what_the_user_drew_on_its_frame(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "one.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder, size=(900, 600)) as window:
        def drag(*spots):
            shown = window.view.target(window.view.shown_image())
            points = [QPoint(round(shown.x() + x * shown.width()), round(shown.y() + y * shown.height())) for x, y in spots]
            QTest.mousePress(window.view, Qt.MouseButton.LeftButton, pos=points[0])
            for point in points[1:]:
                QTest.mouseMove(window.view, point)
            QTest.mouseRelease(window.view, Qt.MouseButton.LeftButton, pos=points[-1])

        def pink():
            shown = window.view.target(window.view.shown_image())
            image = window.view.grab().toImage()
            x, y = round(shown.x() + 0.5 * shown.width()), round(shown.y() + 0.25 * shown.height())
            return any(image.pixelColor(x, y + off).name().upper() == "#FF4D8D" for off in (-2, -1, 0, 1, 2))

        assert _wait(lambda: window.meta is not None)
        window.player.step(5)
        _key(window, Qt.Key.Key_M)
        assert _wait(lambda: window.sketch._shown() == 5)
        drag((0.3, 0.25), (0.5, 0.25), (0.7, 0.25))
        window.note_panel.tools["arrow"].click()
        window.note_panel.color.click()
        palette = window.sketch.palette
        assert palette.isVisible()
        QTest.mouseClick(palette, Qt.MouseButton.LeftButton, pos=palette.strip.center().toPoint())
        QTest.mouseClick(palette, Qt.MouseButton.LeftButton, pos=palette.square.bottomLeft().toPoint())
        palette.close()
        drag((0.2, 0.8), (0.6, 0.6), (0.8, 0.8))
        drag((0.5, 0.5), (0.5, 0.5))  # A stray click draws nothing.
        assert [mark["tool"] for mark in window.sketch.marks] == ["pen", "arrow"] and pink()
        assert window.focusWidget() is window.note_panel.comment  # Typing and Ctrl+Z follow a stroke.
        assert [mark["color"] for mark in window.sketch.marks] == ["#FF4D8D", "#000000"]
        QTest.keyClicks(window.note_panel.comment, "x")
        QTest.keyClick(window.note_panel.comment, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        assert not window.note_panel.comment.text() and len(window.sketch.marks) == 2  # Newest first: the typing.
        QTest.keyClick(window.note_panel.comment, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        assert len(window.sketch.marks) == 1 and window.view.zoom == 1
        window.player.go_to_time(0)  # Another frame hides the drawing, and a new stroke returns to its own frame.
        assert _wait(lambda: window.sketch._shown() == 0) and not pink()
        drag((0.1, 0.1), (0.2, 0.2))
        assert _wait(lambda: window.sketch._shown() == 5) and len(window.sketch.marks) == 1 and pink()
        QTest.keyClicks(window.note_panel.comment, "Remove this glow")
        QTest.keyClick(window.note_panel.comment, Qt.Key.Key_Return)
        assert _wait(lambda: window.note_panel.every)
        note = window.note_panel.every[0]
        assert note["sketch"]["frame"] == 5 and note["sketch"]["marks"][0]["points"][0] == pytest.approx([0.3, 0.25], abs=0.01)
        assert not window.sketch.marks and not pink()
        _key(window, Qt.Key.Key_M)
        window.sketch.shortcut.activated.emit()  # The next note never brings back the previous text.
        assert not window.note_panel.comment.text()
        window.note_panel.close_notes()
        _key(window, Qt.Key.Key_N)
        assert _wait(pink)  # The open note shows its drawing again.
        window.player.step(1)
        assert _wait(lambda: window.sketch._shown() == 6) and not pink()


def _project_row(tmp_path, name, kind, *, versions=2, size=3_000_000):
    return dict(live=str(tmp_path), session=name, name=name, place=name, kind=kind, versions=versions, modified=1.0,
                agent=None, waiting=0, to_check=0, current=name == "a", active=name == "a", latest=None,
                size=size, thumb=None)


@pytest.mark.parametrize("whole", [False, True])
def test_delete_only_open_project_and_receive_the_next_version(tmp_path, monkeypatch, whole):
    app = QApplication.instance() or QApplication([])
    source = _movie(tmp_path / "source.mp4", "red")
    root = tmp_path / "output/solo" if whole else tmp_path
    folder = root / "output/live"
    version = publish(source, folder, why=WHY)
    trash = tmp_path / "trash"
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta is not None)
        window.player.show_frame(3)
        assert _wait(lambda: window.player.stepping is None)
        window.buttons["projects"].click()
        panel = window.panels["projects"]
        assert _wait(lambda: panel.current() is not None)
        review = panel.review

        def confirm():
            panel.delete_button.click()
            assert _wait(lambda: review.isVisible() and review.confirm.isEnabled())
            if whole:
                review.toggle.click()
                review.check.click()
                assert _wait(lambda: review.include.isVisible())
                review.include.click()
            review.confirm.click()
            assert _wait(review.isHidden), review.summary.text()

        monkeypatch.setattr("clipflow.live.session._trash", lambda path: False)
        confirm()
        assert "Nothing was deleted" in panel.status.text()
        assert version.is_file() and _wait(lambda: window.meta is not None)
        monkeypatch.setattr("clipflow.live.session._trash", lambda path: bool(path.rename(trash)))
        confirm()
        assert not panel.rows and not panel.projects.count(), panel.status.text()
        assert window.current is window.meta is None and window.player.media.source().isEmpty()
        assert not version.exists() and source.is_file()
        assert (trash / version.relative_to(root) if whole else trash / version.name).is_file()
        assert root.exists() != whole
        assert window.session.folder == tmp_path / "output/live"
        window.buttons["projects"].click()
        later = publish(source, window.session.folder, why=WHY)
        assert _wait(lambda: window.meta is not None and window.current["path"] == later)


def test_a_project_is_deleted_only_after_a_confirming_click(tmp_path):
    from PySide6.QtWidgets import QWidget

    from clipflow.live.window.panels.projects import ProjectsPanel

    app = QApplication.instance() or QApplication([])
    rows = [_project_row(tmp_path, name, "live") for name in "ab"]
    deleted, checks = [], []
    whole = None

    class Session:
        def execute(self, request):
            if request["action"] == "delete_project":
                assert not request["expected"]["folders"]
                deleted.append((request["session"], request["files"]))
                rows.pop()
            if request["action"] == "project_files":
                checks.append(request["files"])
                more = request["files"]
                return dict(current=request["session"] == "a", size=3_000_000,
                            videos=["first.mp4", "second.mp4"], metadata=[".plan.json"],
                            folders=[whole or "output/mcp/audio"] if more else [],
                            extra=2_000_000 if more else 0, whole=whole if more else None)
            if request["action"] == "project_details":
                return dict(video=None, why=None, version=1, notes=[])
            return dict(projects=[dict(row) for row in rows], requirements=[])

    class Now:
        def call(self, channel, work, then, failed):
            then(work())

    window = QWidget()
    window.resize(900, 600)
    panel = ProjectsPanel(window, Session(), Now(), lambda result: None, pytest.fail)
    window.show()
    panel.open()
    assert panel.delete_button.isEnabled()
    panel.projects.setCurrentRow(1)
    panel.delete_button.click()
    review = panel.review
    assert review.isVisible() and checks == [False]
    assert "3 MB" in review.summary.text() and "second.mp4" in review.paths.toPlainText()
    assert "permanently deleted" in review.warning.text() and review.include.isHidden()
    assert "2 versions" in review.summary.text() and not review.paths.isVisible()
    compact = review.height(), review.toggle.y()
    review.toggle.click()
    app.processEvents()
    assert review.height() > compact[0] and review.toggle.y() == compact[1]
    assert review.paths.isVisible() and review.check.isVisible() and checks == [False]
    review.check.click()
    assert checks == [False, True] and not review.include.isChecked()
    assert "output/mcp/audio" in review.paths.toPlainText() and "3 MB" in review.summary.text()
    review.include.click()
    assert "5 MB" in review.summary.text() and "included" in review.paths.toPlainText()
    review.toggle.click()
    app.processEvents()
    assert (review.height(), review.toggle.y()) == compact
    assert not review.include.isChecked() and "3 MB" in review.summary.text()
    review.toggle.click()
    review.keep.click()
    whole = "output/example"
    panel.ask_deletion()
    assert not review.paths.isVisible()
    review.toggle.click()
    review.check.click()
    assert not review.include.isChecked() and "output/example" in review.paths.toPlainText()
    review.include.click()
    assert "entire folder" in review.confirm.text() and "including source footage" in review.warning.text()
    assert "2 MB" in review.summary.text()
    review.keep.click()
    for key in (Qt.Key.Key_Return, Qt.Key.Key_Escape):
        panel.ask_deletion()
        QTest.keyClick(review, key)
        assert review.isHidden() and panel.delete_button.isVisible()
    assert not deleted
    panel.delete_button.click()
    assert not review.include.isChecked()
    review.confirm.click()
    assert deleted == [("b", False)] and panel.projects.count() == 1 and review.isHidden()
    assert panel.status.text() == ""
    window.close()
    app.processEvents()
