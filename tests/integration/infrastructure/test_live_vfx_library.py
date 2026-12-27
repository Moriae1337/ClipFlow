"""Check discovery and playback across independent project and library scopes."""

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.live.library_data import Library
from clipflow.live.library_previews import preview
from clipflow.picture.effects.python.python_library import CustomVFXLibrary


def make_package(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    author = tmp_path / "author"
    author.mkdir()
    (author / "fx.py").write_text("raise RuntimeError('never import')\ndef render(frame, ctx, params): return frame\n")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=160x90:d=1",
                    "-an", "-c:v", "libx264", str(author / "demo.mp4")], check=True)
    api = CustomVFXLibrary(author)
    return api, api.save("hotspots", source="fx.py", preview="demo.mp4", name="Hotspots",
                         description="Isolate bright colored highlights.", tags=["S_Hotspots", "neon"])


def test_shared_registry_previews_and_integrity(tmp_path, monkeypatch):
    from clipflow.core.workspace import Workspace
    from clipflow.picture.trials.visual_audition import cards

    api, local = make_package(tmp_path, monkeypatch)
    library = Library(tmp_path)
    assert not library.page("effects", "s_hotspots")["items"]
    receipt = api.publish(local["slug"], revision=local["revision"])
    row, = library.page("effects", "S_Hotspots colored")["items"]
    assert row["key"] == "python:" + receipt["revision"]
    assert row["scope"] == "personal"
    assert row["key"] in {card.key for card in cards(Workspace(tmp_path))}
    assert Library(api.root).page("effects", "s_hotspots")["total"] == 1
    view = preview(library, "effects", row["key"], tmp_path / "previews")
    assert Path(view["image"]).is_file() and view["play"] == "video" and not view["motion"]
    assert Path(view["media"]) == Path(receipt["path"]) / "preview.mp4"
    (Path(receipt["path"]) / "effect.py").write_text("pass")
    broken = preview(library, "effects", row["key"], tmp_path / "previews")
    assert "changed" in broken["problem"] and not broken["play"]


def test_rows_never_carry_the_stamp_of_a_later_publication(tmp_path, monkeypatch):
    from threading import Thread

    api, local = make_package(tmp_path, monkeypatch)
    library = Library(tmp_path)
    library.page("visual")
    listing, readers = library.listing, []

    def publish_meanwhile(source, refresh=False):
        rows = listing(source, refresh)
        if source == "overlays" and not readers:  # The effects were read already.
            api.publish(local["slug"], revision=local["revision"])
            readers.append(Thread(target=listing, args=("effects",)))
            readers[0].start()
            readers[0].join(3)
        return rows

    library.listing = publish_meanwhile
    page = library.page("visual", "s_hotspots")
    readers[0].join()
    assert not page["items"] and page["stamp"] != library.visual_stamp("visual")
    assert library.page("visual", "s_hotspots")["total"] == 1


def test_open_qt_panel_detects_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtWidgets import QApplication, QWidget

    from clipflow.live.player_service import ReviewSession
    from clipflow.live.window.panels.library_panel import LibraryPanel, request_text
    from clipflow.live.window.widgets import Background

    app = QApplication.instance() or QApplication([])

    def wait(predicate):
        end = time.monotonic() + 15
        while time.monotonic() < end:
            app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError(panel.footer.text())

    api, local = make_package(tmp_path, monkeypatch)
    window = QWidget()
    window.resize(1200, 760)
    background = Background()
    session = ReviewSession(tmp_path / "live", tmp_path / "cache", base=tmp_path)
    monkeypatch.setattr(session.meaning, "search", lambda category, query: [])
    panel = LibraryPanel(window, session, background)
    window.show()
    try:
        panel.choose("visual")
        panel.filter.setText("s_hotspots")
        panel.typing.stop()  # Its late search would otherwise overlap the publication below.
        panel.open()
        wait(lambda: panel.visual_stamp and panel.list.count() == 0)
        api.publish("hotspots", revision=local["revision"])
        wait(lambda: panel.preview.mode == "video" and panel.list.count() == 1)
        assert "colored highlights" in panel.detail.text()
        assert request_text(panel.item) == f"Use this effect here: Hotspots ({panel.item['key']})"
        panel.preview.toggle_play()
        wait(lambda: panel.preview.playing())
    finally:
        panel.hide()
        panel.stop()
        background.close()
        window.close()


def test_personal_shot_recipe_appears_in_effects(tmp_path, monkeypatch):
    from clipflow.core.workspace import Workspace
    from clipflow.picture.effects.custom_recipes import publish_visual, save_custom

    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    author = tmp_path / "author"
    author.mkdir()
    ws = Workspace(author)
    lib = Library(tmp_path)
    assert not lib.page("effects", "prism glow")["items"]
    saved = save_custom(ws, "Prism Glow", 30, None, {"effects": [{"kind": "bloom"}]}, 12, None, False)
    publish_visual(ws, {"recipe_id": saved["id"], "description": "Bright particles", "tags": ["neon"]})
    row, = lib.page("effects", "prism neon")["items"]
    assert row["key"] == saved["id"] and row["scope"] == "personal"
    assert Path(preview(lib, "effects", row["key"], tmp_path / "preview")["image"]).is_file()


def test_scrolling_shots_is_smooth_and_reads_only_visible_frames(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget

    from clipflow.live.window.panels.library_panel import ENTRY, TILE, LibraryPanel
    from clipflow.live.window.widgets import Background

    app = QApplication.instance() or QApplication([])
    asked = []

    class Session:
        meaning = SimpleNamespace(close=lambda: None)

        def execute(self, request):
            if request["action"] == "shot_image":
                asked.append(int(request["start"]))
                time.sleep(0.01)
                return ""
            items = [dict(kind="shot", key=str(i), title=str(i), meta="", used=False, path="a.mp4", source="footage",
                          start=float(i), end=i + 1.0) for i in range(300)]
            return dict(category="media", items=items, total=300, offset=0, limit=300, groups=[], key="", kind="shot")

    window, background = QWidget(), Background()
    window.resize(1200, 760)
    panel = LibraryPanel(window, Session(), background)
    panel.resize(1200, 760)
    window.show()

    def wait(predicate):
        end = time.monotonic() + 15
        while not predicate():
            assert time.monotonic() < end
            app.processEvents()
            time.sleep(0.002)

    try:
        panel.open()
        wait(lambda: panel.list.count() == 300)
        bar = panel.list.verticalScrollBar()
        wait(lambda: bar.maximum() > 0)
        assert 3 * bar.singleStep() < TILE.height()
        for step in range(1, 61):
            bar.setValue(bar.maximum() * step // 60)
        before = len(asked)
        wait(lambda: "thumb" in panel.list.item(299).data(ENTRY))
        assert len(asked) - before < 40
    finally:
        panel.hide()
        panel.stop()
        background.close()
        window.close()


def test_a_marked_part_of_a_sound_plays_and_is_attached(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QImage, QKeyEvent
    from PySide6.QtWidgets import QApplication, QWidget

    from clipflow.live.window.panels.library_panel import LibraryPanel
    from clipflow.live.window.widgets import Background

    app = QApplication.instance() or QApplication([])
    sound, wave = tmp_path / "hit.wav", tmp_path / "wave.png"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(sound)], check=True)
    picture = QImage(600, 160, QImage.Format.Format_RGB32)
    picture.fill(0)
    picture.save(str(wave))

    class Session:
        meaning = SimpleNamespace(close=lambda: None)

        def execute(self, request):
            if request["action"] == "library_item":
                return dict(kind="sound", key=request["key"], image=str(wave), play="audio", media=str(sound))
            items = [dict(kind="sound", key=key, title=key, meta="", source="sounds", path=str(sound))
                     for key in ("hit", "[other")]
            return dict(category=request["category"], items=items, total=2, offset=0, limit=300, groups=[])

    window, background = QWidget(), Background()
    window.resize(1200, 760)
    panel = LibraryPanel(window, Session(), background)
    panel.resize(1200, 760)
    window.show()
    preview, attached = panel.preview, []
    panel.attach.connect(lambda *words: attached.append(words))

    def wait(predicate):
        end = time.monotonic() + 15
        while not predicate():
            assert time.monotonic() < end
            app.processEvents()
            time.sleep(0.005)

    def press(widget, key, text, at):
        preview._seek(at)
        wait(lambda: preview.player.position() == at)
        app.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text))

    try:
        panel.choose("audio")
        panel.open()
        wait(lambda: preview.mode == "audio" and preview.player.duration() > 2900)
        panel.take.click()
        assert attached.pop() == ("hit", "Use this sound here: hit (hit)")

        # The list does not jump to a title and the search box does not type the key.
        press(panel.list, Qt.Key.Key_BracketRight, "]", 1200)
        press(panel.filter, Qt.Key.Key_BracketLeft, "[", 500)
        assert preview.marks == [500, 1200] == preview.seek.marks
        assert panel.item["key"] == "hit" and not panel.filter.text()
        panel.take.click()
        assert attached.pop() == ("hit  0.50-1.20s", "Use this sound here: hit (hit), only 0.50-1.20s of it")

        # Playback stops at the end of the part and starts it again.
        preview.toggle_play()
        wait(lambda: preview.playing() and preview.player.position() > 600)
        wait(lambda: not preview.playing())
        wait(lambda: preview.player.position() == 500)

        # Marks set the other way round are swapped, a click clears them, another item starts without any.
        press(panel, Qt.Key.Key_BracketLeft, "[", 2000)
        assert preview.marks == [1200, 2000]
        preview.unmark.click()
        assert preview.part() is None and preview.unmark.isHidden()
        press(panel, Qt.Key.Key_BracketLeft, "[", 1000)
        assert preview.part() == (1.0, preview.player.duration() / 1000)
        wait(lambda: preview.wave is not None)
        previous = preview.picture.pixmap().cacheKey()
        panel.list.setCurrentRow(1)
        assert preview.picture.pixmap().cacheKey() == previous
        assert preview.mode == "audio" and preview.play.isVisible()
        assert preview.wave is None and preview.loading.isActive()
        assert preview.part() is None
        wait(lambda: preview.wave is not None)
        assert not preview.loading.isActive()
    finally:
        panel.hide()
        panel.stop()
        background.close()
        window.close()


def test_a_slow_preview_does_not_hold_up_the_next_tab(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from threading import Event

    from PySide6.QtWidgets import QApplication, QWidget

    from clipflow.live.window.panels.library_panel import ENTRY, LibraryPanel
    from clipflow.live.window.widgets import Background

    app = QApplication.instance() or QApplication([])
    release, asked = Event(), []

    class Session:
        meaning = SimpleNamespace(close=lambda: None)

        def execute(self, request):
            asked.append(request["action"])
            if request["action"] == "library_item":
                release.wait(15)
                return dict(request["item"], play=None, media=None, motion=False)
            if request["action"] == "library_card":
                return "card.png"
            if request["action"] != "library":
                return None
            source = {"media": "footage", "visual": "overlays", "audio": "sounds"}[request["category"]]
            row = dict(kind="video", key=request["category"], title=source, meta="", path="", source=source)
            return dict(category=request["category"], items=[row], total=1, offset=0, limit=300, groups=[])

    def wait(predicate):
        end = time.monotonic() + 10
        while not predicate():
            assert time.monotonic() < end
            app.processEvents()
            time.sleep(0.002)

    window, background = QWidget(), Background()
    panel = LibraryPanel(window, Session(), background)
    window.show()
    try:
        panel.open()
        wait(lambda: "library_item" in asked)
        for category in ("audio", "visual"):
            panel.choose(category)
            wait(lambda category=category: panel.list.count() == 1 and panel.list.item(0).data(ENTRY)["key"] == category)
        wait(lambda: panel.list.item(0).data(ENTRY).get("thumb") == "card.png")
        assert not release.is_set()
        release.set()
        wait(lambda: "library_warm" in asked)
        assert asked.count("library_warm") == 1
    finally:
        release.set()
        panel.hide()
        panel.stop()
        background.close()
        window.close()


def test_the_library_is_read_ahead_and_not_drawn_again(tmp_path):
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication, QWidget

    from clipflow.live.window.panels.library_panel import ENTRY, LibraryPanel
    from clipflow.live.window.widgets import Background

    app = QApplication.instance() or QApplication([])
    picture = tmp_path / "shot.png"
    image = QImage(64, 36, QImage.Format.Format_RGB32)
    image.fill(0x336699)
    image.save(str(picture))
    titles = ["one", "two"]

    class Meaning:
        def close(self):
            pass

    class Session:
        meaning = Meaning()

        def execute(self, request):
            if request["action"] == "shot_image":
                return str(picture)
            if request["action"] == "library_item":
                return dict(request["item"], image=str(picture))
            if request["action"] != "library":
                return None
            rows = [dict(kind="shot", source="footage", key=name, title=name, meta="", path=str(picture), start=0, end=0,
                         used=False, reference=name) for name in titles]
            return dict(category="media", items=rows, total=len(rows), groups=[], empty="", offset=0, limit=9)

    def wait(ready):
        deadline = time.time() + 10
        while not ready() and time.time() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert ready()

    window = QWidget()
    window.resize(900, 600)
    background = Background()
    panel = LibraryPanel(window, Session(), background)
    thumbs = lambda: [panel.list.item(row).data(ENTRY).get("thumb") for row in range(panel.list.count())]  # noqa: E731
    window.show()
    try:
        wait(lambda: panel.card)
        panel.open()
        assert thumbs() == [str(picture)] * 2 and not panel.preview.picture.pixmap().isNull()
        panel.list.setCurrentRow(1)
        first = panel.list.item(0)
        wait(lambda: len(panel.fresh) == 2 and panel.card)
        panel.hide()
        panel.open()
        assert panel.name.text() == "two" and not panel.preview.picture.pixmap().isNull()
        wait(lambda: len(panel.fresh) == 2)
        assert panel.list.item(0) is first  # The same answer leaves the list alone.
        titles.insert(0, "new")
        panel.request(refresh=False)
        wait(lambda: panel.list.count() == 3)
        assert panel.name.text() == "two" and panel.list.currentRow() == 2 and thumbs()[1:] == [str(picture)] * 2
    finally:
        panel.hide()
        panel.stop()
        background.close()
        window.close()
        app.processEvents()


def test_page_buttons_show_only_where_there_is_a_page(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtWidgets import QApplication, QWidget

    from clipflow.live.window.panels.library_panel import LibraryPanel
    from clipflow.live.window.widgets import Background

    app = QApplication.instance() or QApplication([])
    session = SimpleNamespace(meaning=SimpleNamespace(close=lambda: None), execute=lambda request: None)
    window, background = QWidget(), Background()
    panel = LibraryPanel(window, session, background)
    window.show()
    panel.show()
    row = dict(kind="sound", key="a", title="a", meta="", path="", source="sounds")
    try:
        for offset, total, shown in ((0, 5, (False, True)), (2, 5, (True, True)), (4, 5, (True, False)),
                                     (0, 1, (False, False))):
            count = min(2, total - offset)
            panel.loaded(dict(category="media", items=[row] * count, total=total, offset=offset, limit=2, groups=[]))
            assert (panel.previous.isVisible(), panel.next.isVisible()) == shown
    finally:
        panel.hide()
        panel.stop()
        background.close()
        window.close()
        app.processEvents()
