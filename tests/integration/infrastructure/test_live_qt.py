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

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.versions import file_name, publish, revisions
from clipflow.live.window.main import LiveWindow
from clipflow.live.window.panels.media_preview import SystemAudioOutput
from clipflow.live.window.panels.settings_panel import card_id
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


def test_comparing_versions_does_not_block_or_retain_replaced_steps(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = LiveWindow(tmp_path, tmp_path / "tmp", base=tmp_path)
    unblock = threading.Event()
    started = threading.Event()
    answers, decoded = [], []

    def block():
        started.set()
        unblock.wait(10)

    try:
        window.run_job("frame", block, answers.append)
        assert _wait(started.is_set)
        for number in range(20):
            window.run_job("frame", lambda n=number: decoded.append(n), answers.append)
        window.run_job("frame", lambda: 42, answers.append)
        unblock.set()
        assert _wait(lambda: answers == [42])
        assert not decoded
        unblock.clear()
        started.clear()
        window.run_job("changes", block, lambda _: None)
        assert _wait(started.is_set)
        window.run_job("frame", lambda: 43, answers.append)
        assert _wait(lambda: answers == [42, 43], 2)
    finally:
        unblock.set()
        window.close()
        app.processEvents()


def test_live_clock_reuses_fixed_times_and_preserves_variable_times(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = LiveWindow(tmp_path, tmp_path / "tmp", base=tmp_path)
    try:
        player = window.player
        window.meta = dict(count=36000, fps=60)
        times = player.frame_times()
        assert player.frame_times() is times
        assert player.frame_at(599.99) == 35999
        window.meta = dict(count=36000, fps=30)
        assert player.frame_times()[30] == 1
        window.meta = dict(count=3, fps=30)
        assert len(player.frame_times()) == 3
        window.meta["times"] = [0, 0.02, 0.15]
        assert player.frame_at(0.1) == 1
        assert player.frame_at(0.15 - 0.5e-6) == 2
        assert player.frame_at(0.15 - 2e-6) == 1
        assert player.frame_at(-1) == 0
        assert player.frame_at(1) == 2
        assert player.frame_times() is window.meta["times"]
        window.meta = {}
        assert player.frame_at(1) == 0
    finally:
        window.close()
        app.processEvents()


def test_live_watcher_keeps_activity_fresh_between_backup_scans(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = LiveWindow(tmp_path, tmp_path / "tmp", base=tmp_path)
    window.timer.stop()
    calls = []

    def scan(channel, work, finish, failed):
        calls.append(channel)
        finish({})

    monkeypatch.setattr(window._scans, "call", scan)
    monkeypatch.setattr(window, "_sync_activity", lambda: calls.append("activity"))
    try:
        for _ in range(7):
            window._tick()
        assert calls == ["activity"] * 6 + ["versions", "activity"]
        calls.clear()
        window.watcher.directoryChanged.emit(str(tmp_path))
        window._tick()
        assert calls == ["versions", "activity", "activity"]
        calls.clear()
        window.watcher.removePath(str(tmp_path))
        window._tick()
        assert calls == ["versions", "activity"]
    finally:
        window.close()
        app.processEvents()


def test_live_poll_coalesces_and_discards_stale_results(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = LiveWindow(tmp_path, tmp_path / "tmp", base=tmp_path)
    window.timer.stop()
    window.watcher.blockSignals(True)
    scans, applied = [], []
    gate = threading.Event()

    def scan(folder, viewed):
        scans.append(threading.get_ident())
        assert gate.wait(5)
        return {}

    monkeypatch.setattr(window, "_read_versions", scan)
    monkeypatch.setattr(window, "_apply_versions", applied.append)
    try:
        for _ in range(10):
            window._poll()
        assert _wait(lambda: len(scans) == 1)
        assert scans[0] != threading.get_ident()
        window.session.viewed = "another-session"
        gate.set()
        assert _wait(lambda: not window._scanning)
        assert len(scans) == 2 and applied == [{}]
    finally:
        gate.set()
        window.close()
        app.processEvents()


@pytest.mark.parametrize("stepping", [None, 0])
def test_loaded_media_does_not_override_a_pending_frame_step(stepping):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from PySide6.QtMultimedia import QMediaPlayer

    from clipflow.live.window.player import Player

    media = Mock(spec=QMediaPlayer)
    player = SimpleNamespace(opening=(750, False), loading=False, stepping=stepping, media=media)
    # Qt can still report the previous source as loaded.
    Player._status(player, QMediaPlayer.MediaStatus.LoadedMedia)
    assert player.opening == (750, False)
    media.setPosition.assert_not_called()

    Player._status(player, QMediaPlayer.MediaStatus.LoadingMedia)
    Player._status(player, QMediaPlayer.MediaStatus.LoadedMedia)
    assert player.opening is None and not player.loading
    if stepping is None:
        media.setPosition.assert_called_once_with(750)
    else:
        media.setPosition.assert_not_called()
    media.play.assert_not_called()


def test_resuming_releases_the_stepping_decoder(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder, why="Check decoder lifetime.")
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path)
    window.show()
    player = window.player
    try:
        assert _wait(lambda: window.meta is not None and player.opening is None)
        assert window.play.toolTip() == "Play (Space)"
        assert window.mute.accessibleName() == "Mute"
        player.audio.setMuted(True)
        assert window.mute.accessibleName() == "Unmute"
        player.step(3)
        assert _wait(lambda: window.view.still is not None)
        clock = player._active_clock
        assert clock._decoder is not None
        player._retire.setInterval(50)
        player.toggle_play()
        assert _wait(lambda: window.play.toolTip() == "Pause (Space)")
        assert _wait(lambda: player._active_clock is None)
        assert clock._decoder is None
        player.step(1)
        assert _wait(lambda: window.view.still is not None and player.stepping is None)
    finally:
        window.close()
        app.processEvents()


def test_reverse_steps_share_one_playback_seek_and_resume_at_the_last_frame(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        player = window.player
        assert _wait(lambda: window.meta and player.opening is None)
        player.step(30)
        assert _wait(lambda: player.stepping is None and window.view.still is not None)
        player._back_timer.setInterval(1000)
        prepared, seeks = [], []
        monkeypatch.setattr(player._active_clock, "prefetch_back", lambda index, cancelled: prepared.append(index))
        monkeypatch.setattr(player.media, "setPosition", seeks.append)
        _key(window, Qt.Key.Key_Left)
        assert _wait(lambda: player.stepping is None)
        assert player.frame == 29 and not prepared and not seeks
        player._back_timer.setInterval(100)
        _key(window, Qt.Key.Key_Left)
        assert _wait(lambda: prepared == [28])
        assert _wait(lambda: seeks == [int(28 / 24 * 1000)])
        _key(window, Qt.Key.Key_Left)
        assert _wait(lambda: player.stepping is None)
        player.toggle_play()
        assert not player._back_timer.isActive()
        assert seeks == [int(28 / 24 * 1000), 1125]


def test_scrub_seeks_first_and_last_and_discards_pending_positions(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        player, seek = window.player, window.seek
        assert _wait(lambda: window.meta and player.opening is None and seek.maximum() >= 1500 and window.view.frame is not None)
        calls = []
        monkeypatch.setattr(player.media, "setPosition", calls.append)
        seek.setSliderDown(True)
        for position in range(100, 1501, 10):
            seek.setSliderPosition(position)
        assert calls == [100]
        player.feed.ready.emit(window.view.frame)
        assert calls == [100, 1500]
        seek.setSliderPosition(1400)
        seek.setSliderDown(False)
        assert calls == [100, 1500, 1400]
        seek.setSliderDown(True)
        seek.setSliderPosition(900)
        seek.setSliderPosition(500)
        player.leave_version(None)
        seek.setSliderDown(False)
        QTest.qWait(60)
        assert calls == [100, 1500, 1400, 900]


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


def test_qt_sound_follows_the_default_device_and_keeps_volume_and_mute(monkeypatch):
    app = QApplication.instance() or QApplication([])
    assert app
    if len(QMediaDevices.audioOutputs()) < 2:
        pytest.skip("needs two audio outputs")
    output = SystemAudioOutput()
    output.setVolume(0.3)
    output.setMuted(True)
    other = next(device for device in QMediaDevices.audioOutputs() if device != output.device())
    monkeypatch.setattr(QMediaDevices, "defaultAudioOutput", staticmethod(lambda: other))
    output.devices.audioOutputsChanged.emit()
    assert output.device() == other
    assert output.volume() == pytest.approx(0.3) and output.isMuted()


def test_general_settings_stay_editable_during_service_checks(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    release = threading.Event()
    started = threading.Event()

    def describe():
        started.set()
        release.wait(10)
        return []

    monkeypatch.setattr(api_keys, "describe", describe)
    with _live_window(app, tmp_path, tmp_path / "output/live") as window:
        window.buttons["settings"].click()
        panel = window.panels["settings"]
        try:
            assert _wait(lambda: started.is_set() and panel.list.count())
            assert "features" not in panel.result
            panel.detail.value.setText("unsaved folder")
        finally:
            release.set()
        assert _wait(lambda: "features" in panel.result)
        assert panel.detail.value.text() == "unsaved folder"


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
    soundfile.write(str(tmp_path / "edit/song.wav"), tone, 22050)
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
        from clipflow.live.window.art import ART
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
        assert settings_panel.detail.choice.currentData() == "14" and settings_panel.detail.state.text() == "Your choice"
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
        from clipflow.setup import connection
        monkeypatch.setattr(connection, "check", lambda key: "Verified" if key == "PIXABAY_API_KEY" else "Unexpected")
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

        # Sounds and music play with a waveform and a position bar; Media belongs to the version on screen.
        version = Path(window.current["path"])
        (version.parent / f".plan-{revision_key(version)}.json").write_text(json.dumps(dict(
            edit=dict(clips=[dict(asset_path="a.mp4", source_start=0.25, source_end=0.75, timeline_start=0)]),
            audio=dict(tracks=[dict(role="music", events=[dict(path="edit/song.wav")])]))))
        library.choose("audio")
        assert _wait(lambda: preview.mode == "audio" and preview.player.source().fileName() == "hit.wav")
        assert preview.play.isVisible() and not preview.effect.isVisible() and preview.seek.isVisible()
        library.choose("media")
        assert _wait(lambda: library.list.count() == 2)  # The song, then the only clip.
        library.list.setCurrentRow(1)
        assert _wait(lambda: preview.mode == "video") and library.item["used"]
        assert _wait(lambda: Path(library.list.item(1).data(Qt.ItemDataRole.UserRole).get("thumb") or "").is_file())
        # Only the chosen part of a video plays, then it returns to its start.
        preview.play_media("video", str(tmp_path / "a.mp4"), span=(0.25, 0.75))
        assert _wait(lambda: preview.player.position() >= 250)
        preview.toggle_play()
        assert _wait(lambda: preview.playing()) and _wait(lambda: not preview.playing())
        assert _wait(lambda: preview.player.position() < 300)
        assert library.group.isHidden()
        library.filter.setText("song")
        assert _wait(lambda: preview.mode == "audio" and preview.player.source().fileName() == "song.wav")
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


def test_crossing_a_range_keeps_the_new_mark_and_stops_looping(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder) as window:
        player = window.player
        assert _wait(lambda: window.meta and player.opening is None)

        def mark(frame, key):
            player.step(frame - player.frame)
            _key(window, key)

        mark(20, Qt.Key.Key_BracketLeft)
        mark(10, Qt.Key.Key_BracketRight)
        assert player.range == [None, 10] and window.seek.range == (None, 10 / 24)
        mark(5, Qt.Key.Key_BracketLeft)
        assert player.range == [5, 10]
        _key(window, Qt.Key.Key_L)
        assert player.looping
        mark(15, Qt.Key.Key_BracketLeft)
        assert player.range == [15, None] and window.seek.range == (15 / 24, None)
        assert not player.looping and not player.loops.isActive()
        mark(15, Qt.Key.Key_BracketRight)
        assert player.range == [15, 15]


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


@pytest.mark.parametrize("title, name", [("Toji | 10s", "Toji 10s.mp4"), ("...", "video.mp4"), ("Caf\u00e9: V01", "Caf\u00e9 V01.mp4")])
def test_saved_file_names_work_on_every_system(title, name):
    assert file_name(title) == name


def test_qt_tab_walks_versions_round(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = _versions(tmp_path, folder)
    # Wide enough for the controls in any font, and as tall as the picture needs.
    with _live_window(app, tmp_path, folder, size=(1500, 1100)) as window:
        tab = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
        back = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        window.player.step(12 - window.player.frame)
        assert _wait(lambda: window.view.still is not None)
        # Record every rail value and frame counter the player shows while it switches versions.
        rail_values, frames = [], []
        set_value, show_clock = window.seek.setValue, window.player.show_clock

        def record_value(value):
            rail_values.append(value)
            return set_value(value)

        window.seek.setValue = record_value
        window.player.show_clock = lambda: (show_clock(), frames.append(window.counter.text()))[0]
        pictures = []

        def record_picture():
            image = window.view.shown_image()
            pictures.append(image.cacheKey() if image is not None else None)

        window.view.changed.connect(record_picture)
        # A pending note read belongs to V03 even if its reply arrives after Tab.
        late = []
        window.request(dict(action="notes", revision=window.current["id"]), late.append)
        for expected in (0, 1, 2, 0):  # From V03, Tab wraps to V01 and keeps going.
            previous = window.view.shown_image().cacheKey()
            pictures.clear()
            window.event(tab)
            record_picture()
            assert pictures[-1] == previous
            assert _wait(lambda e=expected: window.current["path"] == paths[e] and window.meta is not None)
            assert _wait(lambda key=previous: window.player.frame == 12 and window.view.still is not None
                         and window.view.still.cacheKey() != key)
            assert set(pictures) == {previous, window.view.still.cacheKey()}
        window.view.changed.disconnect(record_picture)
        assert not late
        window.event(back)
        assert _wait(lambda: window.current["path"] == paths[2] and window.meta is not None)
        # Nothing jumped back to the start on the way: the handle stayed on the moment (0.5 s).
        assert rail_values and all(abs(value - 500) <= 80 for value in rail_values), rail_values
        assert frames and {text.split("/")[0] for text in frames} == {"F12"}, frames
        window.seek.setValue, window.player.show_clock = set_value, show_clock

        # A click on the rail while playing jumps there instead of stepping one page.
        window.player.audio.setMuted(True)
        window.player.toggle_play()
        assert _wait(lambda: window.player.media.playbackState() == window.player.media.PlaybackState.PlayingState)
        rail = window.seek
        spot = QPointF(rail.width() * 0.75, rail.height() / 2)
        rail.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, spot, rail.mapToGlobal(spot),
                                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                                         Qt.KeyboardModifier.NoModifier))
        rail.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, spot, rail.mapToGlobal(spot),
                                           Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                                           Qt.KeyboardModifier.NoModifier))
        assert _wait(lambda: 1200 <= window.player.media.position() <= 2000), window.player.media.position()
        assert window.player.media.playbackState() == window.player.media.PlaybackState.PlayingState
        window.player.toggle_play()

        # Tab while playing keeps playing from the same moment; the rail never runs back toward the start.
        window.player.go_to_time(0.2)
        window.player.toggle_play()
        assert _wait(lambda: window.player.media.position() >= 300)
        rail_values.clear()
        window.seek.setValue = record_value
        start = window.player.media.position()
        window.event(tab)
        assert _wait(lambda: window.current["path"] == paths[0] and window.meta is not None)
        assert _wait(lambda: window.player.media.position() >= start + 200), window.player.media.position()
        assert window.player.media.playbackState() == window.player.media.PlaybackState.PlayingState
        window.seek.setValue = set_value
        assert rail_values and min(rail_values) >= start - 80, (start, rail_values)
        window.player.toggle_play()

        # The wheel zooms at the cursor: the image point under it stays put.
        screen = window.view
        assert _wait(lambda: screen.shown_image() is not None)
        image = screen.shown_image()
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
        assert _wait(lambda: screen.shown_image() is not None)
        _key(window, Qt.Key.Key_Minus)
        assert abs(screen.zoom - 1.25) < 1e-6
        _key(window, Qt.Key.Key_0)
        assert screen.zoom == 1 and screen.center == QPointF(0.5, 0.5)


def test_qt_tab_keeps_the_moment_through_a_shorter_version(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = _versions(tmp_path, folder, middle=0.5)
    with _live_window(app, tmp_path, folder) as window:
        tab = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        window.select(0)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[0])
        window.player.step(36 - window.player.frame)  # 1.5 s: past the end of the 0.5 s version.
        assert _wait(lambda: window.view.still is not None and window.player.frame == 36)
        window.event(tab)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[1])
        assert _wait(lambda: window.player.frame == len(window.player.frame_times()) - 1)  # The short version shows its end.
        window.event(tab)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[2])
        assert _wait(lambda: window.player.frame == 36), window.player.frame
        assert abs(window.seek.value() - 1500) <= 1, window.seek.value()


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


def test_compare_in_notes_puts_the_noted_version_beside_the_newest(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    old = publish(_movie(tmp_path / "a.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder, size=(1500, 800)) as window:
        panel = window.note_panel
        assert _wait(lambda: window.meta is not None)
        window.player.step(10 - window.player.frame)
        _key(window, Qt.Key.Key_M)
        panel.comment.setText("Make it blue")
        panel.comment.returnPressed.emit()
        assert _wait(lambda: len(window.note_panel.every) == 1)
        window.latest.setChecked(True)
        new = publish(_movie(tmp_path / "b.mp4", "blue"), folder, why=WHY)
        assert _wait(lambda: window.meta is not None and window.current["path"] == new)
        for start in (1, 0):  # From the newest version, then from the noted one.
            window.versions.setCurrentIndex(start)
            window.versions.activated.emit(start)
            assert _wait(lambda start=start: window.meta is not None and window.versions.currentIndex() == start)
            window.note_panel.show_notes()
            assert _wait(panel.compare_button.isEnabled)
            panel.compare_button.click()
            assert _wait(lambda: window.meta is not None and window.player.frame == 10)
            assert window.current["path"] == new and window.comparison.followers[0].item["path"] == old
            assert [screen.tag for screen in window.comparison.order] == ["1  V01", "2  V02"]
            assert _wait(lambda: window.comparison.followers[0].view.counter == "F10/48")
            panel.compare_button.click()  # Again goes back to one picture.
            assert not window.comparison.followers
        panel.compare_button.click()
        follower, late = window.comparison.followers[0], []
        monkeypatch.setattr(follower, "run", lambda channel, work, then: late.append((work, then)))
        follower._exact(0.5)
        window.comparison.end()
        QTest.qWait(50)
        work, then = late[0]
        then(work())  # A frame that arrives after its picture was closed is dropped without an error.


def test_qt_viewing_speed_is_shared_by_compared_versions_and_kept_between_them(tmp_path):
    from clipflow.live.window.screen import SPEEDS

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = [publish(_movie(tmp_path / f"{name}.mp4", color, 6), folder, why=WHY)
             for name, color in (("a", "red"), ("b", "blue"))]
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[1])
        window.player.audio.setMuted(True)
        assert window.speed.text() == "1x"
        assert [action.text() for action in window.speed.options().actions()] == ["2x", "1.5x", "1x", "0.5x", "0.25x"]
        for _ in SPEEDS:  # The slowest speed is where it stops.
            _key(window, Qt.Key.Key_Less)
        assert window.speed.text() == "0.25x" and window.player.media.playbackRate() == 0.25
        _key(window, Qt.Key.Key_Greater)

        # Another version opens at the chosen speed, and a compared one plays along at it.
        _key(window, Qt.Key.Key_PageUp)
        assert _wait(lambda: window.meta is not None and window.current["path"] == paths[0])
        _key(window, Qt.Key.Key_C)
        other = window.comparison.followers[0]
        _key(window, Qt.Key.Key_Home)
        assert _wait(lambda: window.player.media.position() >= 400)
        before, began = window.player.media.position(), time.perf_counter()
        assert _wait(lambda: window.player.media.position() >= before + 600)
        assert 0.35 < 0.6 / (time.perf_counter() - began) < 0.65
        assert window.player.media.playbackRate() == 0.5 and abs(other.media.playbackRate() - 0.5) <= 0.041
        assert abs(other.media.position() - window.player.media.position()) < 200

        window.speed.options().actions()[0].trigger()  # 2x while playing: the other picture follows.
        assert _wait(lambda: window.player.media.playbackRate() == 2 and abs(other.media.playbackRate() - 2) <= 0.17)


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


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows for the Latin layout")
def test_qt_punctuation_keys_are_read_in_the_users_latin_layout():
    from clipflow.live.window import keyboard as keys

    if keys._latin_layout() is None:
        pytest.skip("no Latin keyboard layout installed")

    def press(key, text, vk, scan, mods=Qt.KeyboardModifier.NoModifier):
        return QKeyEvent(QEvent.Type.KeyPress, key, mods, scan, vk, 0, text)

    # The keys right of P type "х" and "ї" on a Ukrainian layout; Windows says what they are in a Latin one.
    assert keys.latin_key(press(0x425, "х", 0xDB, 0x1A)) == Qt.Key.Key_BracketLeft
    assert keys.latin_key(press(0x407, "ї", 0xDD, 0x1B)) == Qt.Key.Key_BracketRight
    assert keys.latin_key(press(0x411, "б", 0xBC, 0x33, Qt.KeyboardModifier.ControlModifier)) == Qt.Key.Key_Comma
    assert keys.latin_key(press(0x2E, ".", 0xBF, 0x35, Qt.KeyboardModifier.ShiftModifier)) == Qt.Key.Key_Question
    assert keys.latin_key(press(0x411, "Б", 0xBC, 0x33, Qt.KeyboardModifier.ShiftModifier)) == Qt.Key.Key_Less
    assert keys.latin_key(press(Qt.Key.Key_Left, "", 0x25, 0x4B)) is None  # Arrows need no help.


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


def _two_clips():
    clip = dict(asset_path="a.mp4", source_start=0, source_end=1, timeline_start=0, timeline_end=1, speed=1)
    second = dict(clip, asset_path="b.mp4", source_start=4, source_end=5, timeline_start=1, timeline_end=2)
    return clip, second


def _project_render(root: Path, color: str, clips: list) -> Path:
    root.mkdir(parents=True)
    video = _movie(root / "preview.mp4", color)
    plan = dict(version=2, fps=24, edit=dict(music_path="bed.wav", music_start=0, music_end=2, clips=clips))
    (root / "project.json").write_text(json.dumps(plan))
    (root / "report.json").write_text(json.dumps(dict(output="preview.mp4", start=0, end=48, total=48)))
    return video


def test_qt_d_lists_what_changed_and_marks_the_rail(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    clip, second = _two_clips()
    publish(_project_render(tmp_path / "one", "red", [clip, second]), folder, why=WHY)
    replaced = dict(second, asset_path="c.mp4", source_start=9, source_end=10)
    latest = publish(_project_render(tmp_path / "two", "blue", [clip, replaced]), folder, why=WHY)
    with _live_window(app, tmp_path, folder, size=(900, 600)) as window:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        assert _wait(lambda: window.change_panel.changes is not None)
        assert window.seek.changes == []  # Marks appear only while the list is shown.
        _key(window, Qt.Key.Key_D)
        assert not window.change_panel.isHidden()
        assert _wait(lambda: window.change_panel.list.count() == 3)  # Both versions and one change.
        assert "b.mp4 4.00s -> c.mp4 9.00s" in window.change_panel.list.item(2).text()
        assert window.seek.changes == [(1.0, 2.0, False)]
        window.change_panel._clicked(window.change_panel.list.item(2))
        assert _wait(lambda: abs(window.player.frame_times()[window.player.frame] - 1.0) < 0.05)
        # The first version has nothing before it.
        window.select(0)
        assert _wait(lambda: window.meta is not None and window.change_panel.changes is None and window.seek.changes == [])
        assert _wait(lambda: "first version" in window.change_panel.title.text())
        _key(window, Qt.Key.Key_Escape)
        assert window.change_panel.isHidden()


def test_qt_change_panel_shows_the_agents_words_apart_from_facts():
    from clipflow.live.window.panels.changes_panel import ChangePanel

    app = QApplication.instance() or QApplication([])
    panel = ChangePanel()
    panel.show_reason("Separate the face. Face reads <now>.")
    assert "Separate the face. Face reads &lt;now&gt;." in panel.reasons.text()
    assert not panel.reasons.isHidden()
    panel.show_reason(None)
    assert panel.reasons.text() == "" and panel.reasons.isHidden()

    # A search opens to what it found; a result asks for itself in the Library.
    found = [dict(title="glow", key="edge_glow", used=True), dict(title="bloom", key="bloom", used=False)]
    panel.show_history([dict(kind="call", source="MCP", at=5.0, text="Searched for effects", note="", phase="done", ms=0, count=1,
                             version=None, seconds=None, found=found, tab="visual")], {})
    asked = []
    panel.wanted.connect(lambda *item: asked.append(item))
    for index in (0, 2):  # The search and its second result.
        panel._clicked(panel.list.item(index))
    rows = [panel.list.item(i).text().strip() for i in range(panel.list.count())]
    assert "2 found" in rows[0] and rows[1:] == ["1  glow  \u2190 used", "2  bloom"]
    assert asked == [("visual", "bloom", "bloom")]
    app.processEvents()


def test_qt_d_lists_the_notes_a_version_answered(tmp_path):
    from clipflow.live.edits.versions import session_files
    from clipflow.live.review import feedback as live_feedback
    from clipflow.live.review.reasons import steps

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    clip, second = _two_clips()
    first = publish(_project_render(tmp_path / "one", "red", [clip, second]), folder, why=WHY)
    old = next(iter(session_files(folder)))
    key = live_feedback.add(folder, old, "Harsh cut", 30, 33, 1.25, 1.375, live_feedback.read_navigation(first))
    # A reply before any new version answers nothing yet.
    live_feedback.update(folder, key, 1, "in_progress", "Looking at it")
    assert live_feedback.answered(folder) == {}
    latest = publish(_project_render(tmp_path / "two", "blue", [clip, second]), folder, why=WHY)
    live_feedback.update(folder, key, 2, "addressed", "Softened the cut")
    new = list(session_files(folder))[-1]
    assert live_feedback.answered(folder) == {key: new}
    first_step, latest_step = steps(folder)
    assert not first_step["notes"]
    assert "Harsh cut" in latest_step["notes"][0] and "Softened the cut" in latest_step["notes"][0]
    with _live_window(app, tmp_path, folder, size=(900, 600)) as window:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        assert _wait(lambda: window.change_panel.answers)
        _key(window, Qt.Key.Key_D)
        assert _wait(lambda: window.change_panel.versions)
        row = window.change_panel.list.item(2).text()
        assert "your note" in row and "Harsh cut" in row and "addressed" in row and "Softened the cut" in row
        window.change_panel._clicked(window.change_panel.list.item(2))
        assert _wait(lambda: abs(window.player.frame_times()[window.player.frame] - 1.25) < 0.05)
        # The version the note was written on answered nothing.
        window.select(0)
        assert _wait(lambda: window.meta is not None and window.current["path"] == first)
        assert _wait(lambda: not window.change_panel.answers)


def test_qt_r_replays_the_agents_decisions_across_versions(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "one.mp4", "red"), folder, why="The turn lands at 0.5 s.")
    why = "Warmer faces at 1.25."
    latest = publish(_movie(tmp_path / "two.mp4", "blue"), folder, why=why)
    with _live_window(app, tmp_path, folder, size=(900, 600)) as window:
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        _key(window, Qt.Key.Key_R)
        # Opens on the description of the shown version and goes to the time it names.
        assert _wait(lambda: window.replay.steps and "Replay 2/2" in window.replay.title.text())
        assert _wait(lambda: window.meta is not None and abs(window.player.frame_times()[window.player.frame] - 1.25) < 0.05)
        assert abs(window.seek.value() - 1250) < 50
        assert window.replay.title.text() == "Replay 2/2  \u00b7  V02"
        assert why in window.replay.body.text()
        assert _wait(lambda: why in window.change_panel.reasons.text())
        # The left arrow steps back a decision: the player opens its version at the time it names.
        _key(window, Qt.Key.Key_Left)
        assert window.replay.title.text() == "Replay 1/2  \u00b7  V01"
        assert _wait(lambda: window.meta is not None and window.versions.currentIndex() == 0
                     and abs(window.player.frame_times()[window.player.frame] - 0.5) < 0.05)
        # Stepping onto the newest version keeps the step's time; "latest" must not open it first.
        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: window.meta is not None and window.versions.currentIndex() == 1
                     and abs(window.player.frame_times()[window.player.frame] - 1.25) < 0.05)
        assert window.latest.isChecked()
        assert not window.replay.forward.isEnabled()
        # A named time is a link on its version.
        assert window.replay.times.isVisible()
        window.replay.times.linkActivated.emit("1.25")
        assert _wait(lambda: window.meta is not None and abs(window.player.frame_times()[window.player.frame] - 1.25) < 0.05)
        _key(window, Qt.Key.Key_Escape)
        assert window.replay.isHidden()
        window.replay.show_step(dict(text=""), 7, 10, 6, [])
        assert window.replay.title.text() == "Replay 7/10  \u00b7  V07"
        assert window.replay.body.isHidden() and window.replay.times.isHidden()
        # Closed, the arrows step frames again.
        frame = window.player.frame
        _key(window, Qt.Key.Key_Right)
        assert _wait(lambda: window.player.frame == frame + 1)


def test_qt_settings_download_runs_detached_and_reports_through_status_files(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CLIPFLOW_ENHANCEMENT_DIR", raising=False)
    from clipflow.core.files import write_json_atomic
    from clipflow.picture.rendering.enhance.enhancement_models import WEIGHTS
    from clipflow.setup import downloads as download_status
    from clipflow.setup import settings as setup_settings

    monkeypatch.setattr(setup_settings, "CHECKOUT_MODELS", tmp_path / "checkout")  # Never a real model folder.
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


def test_a_long_note_never_widens_the_notes_panel():
    from clipflow.live.window.panels.notes import NotePanel

    QApplication.instance() or QApplication([])
    panel = NotePanel()
    short = panel.minimumSizeHint().width()
    note = dict(id=1, frame=166, end_frame=202, status="addressed", revision="r", text="slow cross " * 60,
                reply="Faster page turn at 6.3s.", position=None)
    panel.update_notes([note], {"r": 6})
    assert panel.list.currentText().startswith("V07  F166-202  addressed")
    assert panel.minimumSizeHint().width() <= short + 40


def test_activity_follows_plain_python_files_without_agent_calls(tmp_path):
    from clipflow.live.edits.projects import agent_seen
    from clipflow.live.review import journal

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    script = tmp_path / "edit.py"
    script.write_text("pass")
    (tmp_path / "untouched.mp4").write_bytes(b"existing")
    (tmp_path / "output/other/output/live").mkdir(parents=True)
    with _live_window(app, tmp_path, folder) as window:
        panel = window.change_panel
        assert panel.isHidden()
        subprocess.run([sys.executable, "-c", """
from pathlib import Path
for i in range(10):
    Path('edit.py').write_text(str(i))
Path('output/work/sound').mkdir(parents=True)
Path('output/work/sound/music.wav').write_bytes(b'audio')
Path('output/live/internal.json').write_text('{}')
Path('output/other/private.py').write_text('pass')
Path('.hidden.py').write_text('pass')
Path('temp.py').touch()
Path('temp.py').unlink()
"""], cwd=tmp_path, check=True)
        assert _wait(lambda: len(journal.entries(folder)) == 2)
        window.changes_button.click()
        assert _wait(lambda: panel.list.count() == 2)
        lines = [" ".join(panel.list.item(i).text().split()) for i in range(2)]
        assert any("SCRIPT modified edit.py" in line for line in lines), lines
        assert any("AUDIO created output/work/sound/music.wav" in line for line in lines)
        script.unlink()
        (tmp_path / "preview.part").touch()
        (tmp_path / "preview.part").rename(tmp_path / "preview.mp4")
        assert _wait(lambda: panel.list.count() == 4)
        _key(window, Qt.Key.Key_D)
        assert panel.isHidden()
        _key(window, Qt.Key.Key_D)
        assert panel.isVisible() and panel.list.count() == 4
        assert agent_seen(folder) is None and not journal.files(folder)
    assert {(row["phase"], row["text"]) for row in journal.entries(folder)} == {
        ("modified", "edit.py"), ("created", "output/work/sound/music.wav"),
        ("deleted", "edit.py"), ("created", "preview.mp4"),
    }
    journal.forget(folder, 0)
    assert not journal.entries(folder)


def test_file_activity_groups_frames_and_switches_projects_with_live(tmp_path):
    from clipflow.live.edits.projects import announce
    from clipflow.live.review import journal

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    second = tmp_path / "output/work/second"
    other = second / "output/live"
    other.mkdir(parents=True)
    frames = tmp_path / "frames"
    frames.mkdir()
    with _live_window(app, tmp_path, folder) as window:
        for n in range(24):
            (frames / f"{n}.png").touch()
        assert _wait(lambda: bool(journal.entries(folder)))
        row, = journal.entries(folder)
        assert row["source"] == "IMAGE" and row["text"].endswith("24 files")
        announce(folder, title="Next edit")
        (tmp_path / "next.py").touch()
        assert _wait(lambda: bool(journal.entries(folder)))
        assert [event["text"] for event in journal.entries(folder)] == ["next.py"]
        assert journal.entries(folder, "0.0") == [row]
        window.show_project(window.session.show(other, None))
        (tmp_path / "ignored.py").touch()
        (second / "cut.py").touch()
        assert _wait(lambda: bool(journal.entries(other)))
        assert [event["text"] for event in journal.entries(other)] == ["cut.py"]
        assert [event["text"] for event in journal.entries(folder)] == ["next.py"]


def test_changes_shows_progress_and_folds_work_under_published_versions(tmp_path):
    from clipflow.live.review import journal

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    movie = _movie(tmp_path / "a.mp4", "red")
    with _live_window(app, tmp_path, folder) as window:
        panel = window.change_panel
        window.changes_button.click()
        assert window.changes_button.text() == "changes"
        assert _wait(lambda: panel.title.text() == "Waiting for changes")
        journal.begin(folder, "search", "prepare_audio.search", {}, time.time())
        journal.finish(folder, "search", "done", 100, found=[dict(title="Wind", key="wind.wav")])
        with journal.sdk_activity(tmp_path, "render", "demo.mp4") as progress:
            progress(32, 128)
            assert _wait(lambda: panel.list.count() == 2 and "25%" in panel.list.item(1).text())
            assert panel.status.text() == "1 running" and "SDK" in panel.list.item(1).text()
        assert _wait(lambda: "done" in panel.list.item(1).text() and "25%" not in panel.list.item(1).text())
        assert "MCP" in panel.list.item(0).text()
        panel._clicked(panel.list.item(0))
        assert "Wind" in panel.list.item(1).text()
        (tmp_path / "demo.py").touch()
        assert _wait(lambda: panel.list.count() == 4 and "demo.py" in panel.list.item(3).text())
        publish(movie, folder, why=WHY)
        assert _wait(lambda: panel.list.count() == 2 and "V01" in panel.list.item(0).text())
        assert WHY in panel.list.item(0).text()
        assert "2 agent actions" in panel.list.item(1).text() and "1 file event" in panel.list.item(1).text()
        panel._clicked(panel.list.item(1))
        assert "Wind" in panel.list.item(3).text() and "demo.py" in panel.list.item(5).text()
        _key(window, Qt.Key.Key_D)
        assert panel.isHidden()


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
        act("two", "edit_visuals.render", {}, "failed", error="No source")
        act("three", "edit_visuals.render", {})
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


def test_viewing_an_older_edit_shows_where_the_agent_works(tmp_path, monkeypatch):
    from clipflow.live.edits import projects as live_projects
    from clipflow.live.review import journal

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)

    def begin(name):
        live_projects.archive(folder)
        (folder / ".session.json").write_text(json.dumps(dict(title=name, phrase="Cutting", started=time.time(),
                                                              previous=list(revisions(folder)))))

    begin("Old")
    old = publish(_movie(tmp_path / "a.mp4", "red"), folder, why="The only version of the old edit.")
    journal.begin(folder, "one", "prepare_audio.lines", dict(video="a.mp4"), time.time())
    begin("New")
    new = publish(_movie(tmp_path / "b.mp4", "blue"), folder, why="The first version of the new edit.")
    with _live_window(app, tmp_path, folder) as window:
        panel = window.panels["projects"]
        assert _wait(lambda: window.meta is not None and window.current["path"] == new)
        assert window.task.text() == "> New / Cutting" and window.task.button.isHidden()
        window.panels.toggle("projects")
        assert _wait(lambda: [row["name"] for row in panel.rows] == ["New", "Old"])
        assert panel.open_button.isHidden()  # Already open.
        side = panel.side
        lines = lambda: [w.text() for w in side.findChildren(QLabel) if not w.isHidden()]  # noqa: E731
        assert _wait(lambda: "The first version of the new edit." in lines())
        assert "LAST VERSION  V01" in lines() and "fps" in panel.facts.text() and "TO CHECK" not in lines()
        panel.projects.setCurrentRow(1)
        assert not panel.open_button.isHidden()
        panel.open_button.click()  # The agent has just worked in the new edit, so that one stays its own.
        assert _wait(lambda: window.meta is not None and window.current["path"] == old)
        assert live_projects.title(folder) == "New" and "goes on in its own edit" in window.status.text()
        assert "viewing Old" in window.task.text() and "New / Cutting" in window.task.text()
        _key(window, Qt.Key.Key_D)
        assert _wait(lambda: window.change_panel.status.text() == "1 running")
        assert "MCP" in window.change_panel.list.item(window.change_panel.list.count() - 1).text()
        latest = publish(_movie(tmp_path / "c.mp4", "green"), folder, why="A second version of the new edit.")
        window.refresh()
        assert [item["path"] for item in window.items] == [old]
        window.task.button.click()
        assert _wait(lambda: window.meta is not None and window.current["path"] == latest)
        assert [item["path"] for item in window.items] == [new, latest] and window.task.button.isHidden()
        assert window.task.here.isHidden()
        window.panels.toggle("projects")
        assert _wait(lambda: not panel.isHidden() and panel.rows[0]["name"] == "New")
        panel.projects.setCurrentRow(1)
        panel.open_button.click()
        assert _wait(lambda: window.meta is not None and window.current["path"] == old)
        assert _wait(lambda: not window.task.here.isHidden())
        window.task.here.click()
        assert _wait(lambda: live_projects.title(folder) == "Old" and window.task.here.isHidden())
        assert _wait(lambda: window.meta is not None and window.current["path"] == old)
        monkeypatch.setattr(live_projects, "AGENT_ACTIVE", 0)  # From here on the agent is idle.
        addition = publish(_movie(tmp_path / "d.mp4", "orange"), folder, why="Continue the reopened edit.")
        window.refresh()
        assert _wait(lambda: [item["path"] for item in window.items] == [old, addition])
        assert {row["title"]: row["versions"] for row in live_projects.sessions(folder)} == {"Old": 2, "New": 2}
        for name, target in [("New", latest), ("Old", addition)]:
            window.panels.toggle("projects")
            assert _wait(lambda name=name: panel.rows[0]["name"] != name and panel.rows[0]["versions"] == 2)
            panel.projects.setCurrentRow(1)
            assert panel.current()["name"] == name
            if name == "New":
                QTest.keyClick(panel.filter, Qt.Key.Key_Return)
            else:
                panel.projects.itemDoubleClicked.emit(panel.projects.currentItem())
            assert _wait(lambda target=target: window.meta is not None and window.current["path"] == target)
            assert live_projects.title(folder) == name


def test_the_rail_shows_loudness_and_turns_gray_while_muted(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder, movie = tmp_path / "output/live", tmp_path / "one.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(_movie(tmp_path / "plain.mp4", "red")), "-f", "lavfi", "-i",
                    "sine=440:d=2:r=44100", "-af", "volume='1-0.4*t':eval=frame", "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", str(movie)], check=True)
    publish(movie, folder, why="A version that gets quieter.")
    with _live_window(app, tmp_path, folder, size=(1500, 700)) as window:
        rail = window.seek
        assert _wait(lambda: len(rail.levels))
        assert rail.levels[20] > 2 * rail.levels[180] > 0

        def sound(seconds):
            shot = rail.grab().toImage()
            return shot.pixelColor(round(rail._x(seconds) * shot.width() / rail.width()),
                                   round((rail.height() / 2 - 3) * shot.height() / rail.height()))

        window.player.go_to_time(1.0)
        assert _wait(lambda: window.seek.value() >= 900)
        assert sound(0.2).green() > sound(0.2).red() + 60  # Green where already played.
        assert rail.toolTip().startswith("Sound")
        window.player.toggle_mute()
        assert sound(0.2).green() < sound(0.2).red() + 30  # Gray while muted.
        window.player.toggle_mute()


def test_full_screen_shows_only_the_picture_until_it_is_left(tmp_path, monkeypatch):
    from clipflow.live.window import fullscreen

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "one.mp4", "red"), folder, why=WHY)
    with _live_window(app, tmp_path, folder, size=(1500, 700)) as window:
        full, spot = window.full, QPoint(300, 100)
        monkeypatch.setattr(fullscreen.QCursor, "pos", lambda: (full.cover or window).mapToGlobal(spot))
        monkeypatch.setattr(fullscreen.Cover, "isActiveWindow", lambda self: True)
        full.poll.setInterval(10**6)  # The test asks by itself.
        assert _wait(lambda: window.meta is not None)
        app.processEvents()
        place, size = window.geometry(), window.view.size()
        editing = (window.restart, window.counter, window.format, window.versions,
                   window.compare, window.changes_button, window.mark)
        assert all(widget.isVisible() for widget in editing)
        normal_height = window.transport.height()
        _key(window, Qt.Key.Key_D)
        _key(window, Qt.Key.Key_F)
        app.processEvents()
        cover = full.cover
        assert cover.isFullScreen() and window.change_panel.isHidden() and window.transport.isHidden()
        assert not full.message.isVisible()
        assert window.view.window() is cover and window.view.size() == cover.size()
        times = window.player.frame
        QTest.keyClick(cover, Qt.Key.Key_Right)
        assert window.player.frame == times + 1  # The player's keys work here too.

        full._rest()
        assert QApplication.overrideCursor() is not None  # An idle pointer hides.
        spot = QPoint(300, cover.height() - 5)
        full._look()
        assert QApplication.overrideCursor() is None and not window.transport.isHidden()
        assert window.transport.geometry().bottom() == cover.rect().bottom()
        opacity = window.transport.graphicsEffect()
        assert _wait(lambda: opacity.opacity() == 1)
        assert window.transport.height() < normal_height
        assert not any(widget.isVisible() for widget in editing)
        assert all(widget.isVisible() for widget in (window.play, window.clock, window.volume, window.mute,
                                                     window.speed, window.loop, window.full_button))
        assert window.clock.text() == "00:00 / 00:02"
        assert window.seek.compact and not window.seek.toolTip()
        assert _wait(lambda: window.seek.maximum() >= 2000)
        QTest.mouseClick(window.seek, Qt.MouseButton.LeftButton, pos=window.seek.rect().center())
        assert _wait(lambda: abs(window.seek.value() - 1000) < 50)
        full._rest()
        assert not window.transport.isHidden()  # The pointer is on the controls.
        spot = QPoint(300, 100)
        full._rest()
        full.bar_fade.setCurrentTime(full.bar_fade.duration() // 2)
        halfway = opacity.opacity()
        assert 0 < halfway < 1 and window.transport.isVisible()
        full.show_bar()
        assert opacity.opacity() == halfway
        assert _wait(lambda: opacity.opacity() == 1)
        full._rest()
        assert _wait(window.transport.isHidden) and window.view.size() == cover.size()
        full.show_bar()

        _key(window, Qt.Key.Key_Escape)
        app.processEvents()
        assert not full.active and QApplication.overrideCursor() is None
        assert window.transport.graphicsEffect() is None
        assert window.view.window() is window and not window.transport.isHidden()
        assert (window.geometry(), window.view.size()) == (place, size)
        assert all(widget.isVisible() for widget in editing)
        assert not window.seek.compact and window.transport.height() == normal_height
        assert window.clock.text() == window.player.frame_clock(window.player.frame)

        _key(window, Qt.Key.Key_F11)
        assert full.active and window.seek.compact
        _key(window, Qt.Key.Key_M)  # A note needs its box, so it ends full screen.
        assert not full.active and window.note_panel.writing and not window.transport.isHidden()
        window.full_button.click()
        assert not full.active and window.note_panel.writing  # The text being written is not lost.
        window.note_panel.close_notes()
        middle = window.view.rect().center()
        assert _wait(lambda: window.view.shown_image() is not None)
        window.view.set_zoom(2.0)
        assert window.view.zoom == 2
        QTest.mouseDClick(window.view, Qt.MouseButton.LeftButton, pos=middle)
        assert window.view.zoom == 1 and not full.active  # A zoomed picture is fitted first.
        QTest.mouseDClick(window.view, Qt.MouseButton.LeftButton, pos=middle)
        assert full.active
        window.panels.toggle("help")
        assert not full.active and window.panels["help"].window() is window and window.transport.isHidden()
        assert window.panels["help"].size() == window.stage.size()


def test_idle_player_only_prepares_the_hovered_panel(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    with _live_window(app, tmp_path, tmp_path / "output/live") as window:
        QTest.qWait(800)
        assert not window.panels.made
        button = window.buttons["projects"]
        with monkeypatch.context() as patch:
            patch.setattr(window.player, "playing", lambda: True)
            app.sendEvent(button, QEvent(QEvent.Type.Enter))
            assert not window.panels.made
        app.sendEvent(button, QEvent(QEvent.Type.Enter))
        panels = window.panels.made
        assert _wait(lambda: panels["projects"].drawn is not None)
        assert list(panels) == ["projects"]
        assert panels["projects"].isHidden()


def test_hover_prepares_once_unless_the_panel_opens_or_window_closes(tmp_path, monkeypatch):
    from clipflow.live.window.panels.library_panel import LibraryPanel
    from clipflow.live.window.panels.projects_panel import ProjectsPanel
    from clipflow.live.window.panels.settings_panel import SettingsPanel

    app = QApplication.instance() or QApplication([])
    prepared = []
    for panel in (LibraryPanel, ProjectsPanel, SettingsPanel):
        monkeypatch.setattr(panel, "prepare", lambda self: prepared.append(self))

    with _live_window(app, tmp_path, tmp_path / "output/live") as window:
        def hover(name):
            app.sendEvent(window.buttons[name], QEvent(QEvent.Type.Enter))

        hover("library")
        hover("library")
        library = window.panels.made["library"]
        assert _wait(lambda: prepared == [library])
        hover("projects")
        window.buttons["projects"].click()
        assert _wait(lambda: window.panels["projects"].drawn is not None)
        assert window.panels.shown() == "projects"
        hover("settings")
        assert "settings" in window.panels.made
    assert prepared == [library]


def test_playback_controls_give_their_room_to_an_open_panel(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "one.mp4", "red"), folder, why=WHY)
    # Wide enough for the controls in any font, so the window keeps its size.
    with _live_window(app, tmp_path, folder, size=(1500, 700)) as window:
        assert _wait(lambda: window.meta is not None)
        app.processEvents()
        picture = window.stage.geometry()
        for name in ("projects", "library"):
            window.panels.toggle(name)
            assert window.transport.isHidden() and not window.task.isVisible()
            assert window.panels[name].size() == window.stage.size() and window.stage.height() > picture.height()
        assert window.panels["library"].take.text() == f"Attach to note at F{window.player.frame}"
        _key(window.panels["library"], Qt.Key.Key_Escape)
        assert not window.transport.isHidden() and window.stage.geometry() == picture


def test_qt_review_strips_take_turns_and_survive_panels(tmp_path):
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    publish(_movie(tmp_path / "one.mp4", "red"), folder, why="Check the opening frame.")
    window = LiveWindow(folder, tmp_path / "tmp", base=tmp_path)
    window.show()
    try:
        assert _wait(lambda: window.meta is not None)
        notes, replay, changes = window.note_panel, window.replay, window.change_panel
        window.notes.click()
        assert notes.isVisible()
        _key(window, Qt.Key.Key_R)
        assert replay.isVisible() and not notes.isVisible()
        assert _wait(lambda: window.replay.steps)
        title = replay.title.text()
        for name in ("projects", "settings", "library", "help"):
            window.buttons[name].click()
            assert window.panels[name].isVisible()
            assert not any(widget.isVisible() for widget in (notes, replay, changes, window.task, window.transport))
        _key(window.panels["help"], Qt.Key.Key_Escape)
        assert replay.isVisible() and replay.title.text() == title
        window.changes_button.click()
        assert changes.isVisible() and not replay.isVisible()
        window.buttons["projects"].click()
        window.notes.click()
        assert notes.isVisible() and not changes.isVisible() and window.panels["projects"].isHidden()
        _key(window, Qt.Key.Key_Escape)
        assert notes.isHidden()
        _key(window, Qt.Key.Key_M)
        notes.comment.setText("Keep this draft")
        window.buttons["library"].click()
        assert not notes.isVisible()
        _key(window.panels["library"], Qt.Key.Key_Escape)
        window.changes_button.click()
        assert notes.isVisible() and changes.isHidden() and notes.comment.text() == "Keep this draft"
        assert window.focusWidget() is notes.comment
    finally:
        window.close()
        app.processEvents()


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


@pytest.mark.parametrize("layout", ["i420", "nv12"])
@pytest.mark.parametrize("width,height", [(330, 186), (172, 96), (160, 90)])
def test_a_playback_picture_is_shrunk_with_its_colors(layout, width, height):
    import cv2
    import numpy as np

    from clipflow.live.window.playback import convert

    picture = np.zeros((360, 640, 3), np.uint8)
    picture[:, :320], picture[:, 320:] = (40, 60, 200), (190, 120, 30)
    planes = cv2.cvtColor(picture, cv2.COLOR_BGR2YUV_I420)
    chroma = list(planes[360:].reshape(2, 180, 320))
    if layout == "nv12":
        chroma = [np.dstack(chroma)]

    image = convert(planes[:360], chroma, (width, 1000))
    assert (image.width(), image.height()) == (width, height)
    for x, expected in ((width // 4, (200, 60, 40)), (3 * width // 4, (30, 120, 190))):
        color = image.pixelColor(x, height // 2)
        assert color.alpha() == 255
        assert np.abs(np.subtract((color.red(), color.green(), color.blue()), expected)).max() <= 4
    assert convert(planes[:360], chroma, (2000, 2000)).width() == 640


def test_unfolding_agent_actions_keeps_the_clicked_line_in_place():
    from clipflow.live.window.panels.changes_panel import ChangePanel

    app = QApplication.instance() or QApplication([])
    entries, keys = [], [f"v{number}" for number in range(20)]
    for number, key in enumerate([*keys, None]):
        entries += [dict(kind="call", source="MCP", at=number * 100 + i, text="Looked", count=1, ms=0, phase="done", note="",
                         version="", seconds=None, found=[]) for i in range(9)]
        if key:
            entries.append(dict(kind="version", version=key, at=number * 100 + 50, note=""))
    panel = ChangePanel()
    panel.resize(900, 300)
    panel.version = 19
    panel.show_history(entries, {key: number for number, key in enumerate(keys)})
    panel.show()
    rows, bar = panel.list, panel.list.verticalScrollBar()
    assert _wait(lambda: bar.value() == bar.maximum() > 0)

    def click(row):
        QTest.mouseClick(rows.viewport(), Qt.MouseButton.LeftButton, pos=rows.visualItemRect(rows.item(row)).center())
        app.processEvents()

    bar.setValue(20)
    for _ in range(2):  # Unfold, then fold.
        height = rows.visualItemRect(rows.item(23)).y()
        click(23)
        assert (bar.value(), rows.visualItemRect(rows.item(23)).y()) == (20, height)

    # The last line has no room below it: its first actions come into view and it stays visible.
    bar.setValue(bar.maximum())
    last = panel.rows.index(("fold", None))
    click(last)  # Recent events start expanded.
    assert rows.count() == last + 1
    click(last)
    seen = rows.viewport().rect()
    assert all(seen.contains(rows.visualItemRect(rows.item(last + i)).center()) for i in range(4))

    # A new agent action does not move a list that is not at its end.
    bar.setValue(20)
    panel.show_history([*entries, dict(entries[0], at=9000)], panel.versions)
    app.processEvents()
    assert bar.value() == 20
    panel.close()


def test_resolving_a_note_moves_on_to_the_next_one():
    from clipflow.live.window.panels.notes import NotePanel

    app = QApplication.instance() or QApplication([])
    panel = NotePanel()
    notes = [dict(id=number, revision="a", frame=number, end_frame=number, text=f"note {number}", status="pending",
                  reply=None) for number in range(4)]
    panel.update_notes(notes, {"a": 0})
    panel.open_list()
    app.processEvents()
    assert panel.note()["id"] == 3 and panel.finished.isHidden()

    panel.select_id(1)
    notes[1] = dict(notes[1], status="resolved")
    panel.update_notes(list(notes), {"a": 0}, 1)
    assert [note["id"] for note in panel.notes] == [0, 2, 3] and panel.note()["id"] == 2
    panel.finished.click()
    assert len(panel.notes) == 4 and panel.note()["id"] == 2
    panel.finished.click()
    panel.select_id(3)
    notes[3] = dict(notes[3], status="resolved")
    panel.update_notes(list(notes), {"a": 0}, 3)
    assert panel.note()["id"] == 2
    panel.close()


def _project_row(tmp_path, name, kind, *, versions=2, size=3_000_000):
    return dict(live=str(tmp_path), session=name, name=name, place=name, kind=kind, versions=versions, modified=1.0,
                agent=None, waiting=0, to_check=0, current=name == "a", active=name == "a", latest=None,
                size=size, thumb=None)


@pytest.mark.parametrize("whole", [False, True])
def test_delete_only_open_project_and_receive_the_next_version(tmp_path, monkeypatch, whole):
    from clipflow.live.session import project_requests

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

        monkeypatch.setattr(project_requests, "_trash", lambda path: False)
        confirm()
        assert "Nothing was deleted" in panel.status.text()
        assert version.is_file() and _wait(lambda: window.meta is not None)
        monkeypatch.setattr(project_requests, "_trash", lambda path: bool(path.rename(trash)))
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

    from clipflow.live.window.panels.projects_panel import ProjectsPanel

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


def test_projects_are_read_before_the_panel_first_opens(tmp_path):
    from PySide6.QtWidgets import QWidget

    from clipflow.live.window.panels.projects_panel import ProjectsPanel

    app = QApplication.instance() or QApplication([])
    row = _project_row(tmp_path, "a", "live", versions=1, size=1)

    class Session:
        def execute(self, request):
            if request["action"] == "project_details":
                return dict(video=None, why=None, version=1, notes=[])
            return dict(projects=[dict(row)], requirements=[])

    class Never:
        def call(self, channel, work, then, failed):
            pass

    window = QWidget()
    panel = ProjectsPanel(window, Session(), Never(), lambda result: None, pytest.fail)
    panel.prepare()
    deadline = time.time() + 10
    while not panel.rows and time.time() < deadline:
        app.processEvents()
        time.sleep(.01)
    window.show()
    panel.open()
    assert panel.projects.count() == 1 and panel.status.text() == ""
    panel.stop()
    window.close()
    app.processEvents()


def test_projects_stay_usable_while_only_visible_previews_load(tmp_path):
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QWidget

    from clipflow.live.window.background import Background
    from clipflow.live.window.panels.projects_panel import ProjectsPanel

    app = QApplication.instance() or QApplication([])
    names = ["a"] + [f"edit-{i:02}" for i in range(1, 40)]
    rows = [dict(_project_row(tmp_path, name, "live"), latest=f"{name}.mp4") for name in names]
    started, release = threading.Event(), threading.Event()
    asked = []
    path = str(tmp_path / "preview.png")
    image = QImage(16, 9, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    assert image.save(path)

    class Session:
        def execute(self, request):
            if request["action"] == "projects":
                return dict(projects=rows, requirements=[])
            if request["action"] == "project_details":
                return dict(video=None, why=None, version=1, notes=[])
            assert request["action"] == "project_preview"
            asked.append(request["session"])
            if len(asked) == 1:
                started.set()
                release.wait(10)
                return path
            if request["session"] == "edit-39":
                raise ValueError("Unreadable frame")
            return path

    window, background = QWidget(), Background()
    window.resize(900, 600)
    panel = ProjectsPanel(window, Session(), background, lambda result: None, pytest.fail)
    try:
        window.show()
        panel.open()
        assert _wait(started.is_set)
        assert panel.projects.count() == len(rows) and not panel.status.text()
        assert asked == ["a"]
        panel.filter.setText("edit-39")
        assert panel.current()["name"] == "edit-39"
        release.set()
        assert _wait(lambda: not panel.early.handlers)
        assert asked == ["a", "edit-39"] and panel.pictured is None
        panel.filter.clear()
        assert _wait(lambda: "edit-38" in asked and not panel.early.handlers)
        assert "edit-20" not in asked
        panel.projects.setCurrentRow(38)
        assert panel.pictured == path
        panel.projects.scrollToTop()
        assert _wait(lambda: "edit-01" in asked and not panel.early.handlers)
        assert "edit-20" not in asked and asked.count("edit-38") == 1
    finally:
        release.set()
        panel.stop()
        background.close()
        window.close()
        app.processEvents()


def test_projects_open_again_without_being_drawn_anew(tmp_path):
    from PySide6.QtWidgets import QWidget

    from clipflow.live.window.panels.projects_panel import ProjectsPanel

    app = QApplication.instance() or QApplication([])
    rows = [_project_row(tmp_path, name, "saved") for name in "abc"]
    whys, asked = dict(a="First cut", b="Louder", c="Calmer"), []

    class Session:
        def execute(self, request):
            asked.append(request["action"])
            if request["action"] == "projects":
                return dict(projects=[dict(row) for row in rows], requirements=[])
            return dict(video=None, why=whys[request["session"]], version=1, notes=[])

    class Now:
        """Answer later, when the test says so."""

        def __init__(self):
            self.waiting = []

        def call(self, channel, work, then, failed):
            self.waiting.append(lambda: then(work()))

        def answer(self):
            while self.waiting:
                self.waiting.pop(0)()

    window, background = QWidget(), Now()
    window.resize(900, 600)
    panel = ProjectsPanel(window, Session(), background, lambda result: None, pytest.fail)
    window.show()
    panel.open()
    assert panel.side.isHidden() and panel.status.text() == "Reading projects..."
    background.answer()

    def shown():
        cards = [panel.projects.itemWidget(panel.projects.item(i)) for i in range(panel.projects.count())]
        story = [panel.story.itemAt(i).widget() for i in range(panel.story.count())]
        return cards, panel.picture.itemAt(0).widget(), [line for line in story if line]

    def words():
        return [line.text() for line in shown()[2]]

    assert "First cut" in words() and len(shown()[0]) == 3
    assert panel.projects.verticalScrollMode() == panel.projects.ScrollMode.ScrollPerPixel
    assert not panel.story_scroll.isHidden()
    assert 0 < panel.story_scroll.maximumHeight() < 150
    before = shown()
    panel.hide()
    panel.open()
    assert shown() == before and panel.status.text() == ""  # Nothing is emptied while it reads.
    rows[1]["agent"] = 5.0  # An old sign of life changes no card.
    background.answer()
    assert shown() == before and asked == ["projects", "project_details"] * 2

    # What did change is still drawn: a new version of the open edit, and one more note on another.
    whys["a"], rows[2]["to_check"] = "Second cut", 1
    panel.open()
    background.answer()
    assert "Second cut" in words() and shown()[1] is before[1] and shown()[0] != before[0]
    assert panel.current()["name"] == "a"

    # An answer dropped by a quicker choice is asked for again.
    panel.projects.setCurrentRow(1)
    background.waiting.clear()
    panel.projects.setCurrentRow(2)
    background.answer()
    panel.projects.setCurrentRow(1)
    background.answer()
    assert any(text in ("Louder", "Calmer") for text in words()) and len(panel.details) == 3
    panel._read(panel.current(), dict(video=None, why=None, version=1, notes=[]))
    app.processEvents()
    assert panel.story_scroll.isHidden()
    assert panel.open_button.y() - panel.name.geometry().bottom() < 20
    panel._read(panel.current(), dict(video=None, why="Long description. " * 200, version=1, notes=[]))
    assert _wait(lambda: panel.story_scroll.verticalScrollBar().maximum() > 0)
    assert panel.delete_button.geometry().bottom() < panel.side.height()
    window.close()
    app.processEvents()
