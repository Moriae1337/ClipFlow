"""Check discovery and playback across independent project and library scopes."""

import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.live.library.library_data import Library
from clipflow.live.library.library_previews import preview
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


def test_basic_listing_skips_the_search_catalog(tmp_path, monkeypatch):
    from clipflow.picture.trials import visual_catalog

    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    monkeypatch.setattr(visual_catalog, "builtins", lambda: pytest.fail("Unexpected catalog lookup"))
    rows = Library(tmp_path).listing("effects")
    assert len([row for row in rows if row["meta"] == "basic"]) == 10


def test_shared_registry_previews_and_integrity(tmp_path, monkeypatch):
    from clipflow.core.workspace import Workspace
    from clipflow.picture.trials.visual_catalog import cards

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


def _library_stub():
    return SimpleNamespace(meaning=SimpleNamespace(close=lambda: None))


@pytest.fixture
def qt_app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@contextmanager
def _panel(app, session, *, size=None, timeout=15, interval=0.01):
    from PySide6.QtWidgets import QWidget

    from clipflow.live.window.background import Background
    from clipflow.live.window.panels.library_panel import LibraryPanel

    window, background = QWidget(), Background()
    if size:
        window.resize(*size)
    panel = LibraryPanel(window, session, background)

    def wait(predicate):
        end = time.monotonic() + timeout
        while not predicate():
            assert time.monotonic() < end, panel.footer.text()
            app.processEvents()
            time.sleep(interval)

    window.show()
    try:
        yield panel, wait
    finally:
        panel.hide()
        panel.stop()
        background.close()
        window.close()
        app.processEvents()


def test_open_qt_panel_detects_publication(tmp_path, monkeypatch, qt_app):
    pytest.importorskip("PySide6.QtMultimedia")

    from clipflow.live.session.review_session import ReviewSession
    from clipflow.live.window.panels.library_panel import request_text

    api, local = make_package(tmp_path, monkeypatch)
    session = ReviewSession(tmp_path / "live", tmp_path / "cache", base=tmp_path)
    monkeypatch.setattr(session.library.meaning, "search", lambda category, query: [])
    with _panel(qt_app, session, size=(1200, 760)) as (panel, wait):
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


def test_personal_shot_recipe_appears_in_effects(tmp_path, monkeypatch):
    from clipflow.core.workspace import Workspace
    from clipflow.picture.effects.custom_recipes import publish_visual, save_custom

    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    author = tmp_path / "author"
    author.mkdir()
    ws = Workspace(author)
    lib = Library(tmp_path)
    assert not lib.page("effects", "prism glow")["items"]
    saved = save_custom(ws, "Prism Glow", 30, None, {"effects": [{"kind": "flash"}]}, 12, None)
    publish_visual(ws, {"recipe_id": saved["id"], "description": "Bright particles", "tags": ["neon"]})
    row, = lib.page("effects", "prism neon")["items"]
    assert row["key"] == saved["id"] and row["scope"] == "personal"
    assert Path(preview(lib, "effects", row["key"], tmp_path / "preview")["image"]).is_file()


def test_scrolling_shots_is_smooth_and_reads_only_visible_frames(qt_app):
    from clipflow.live.window.panels.library_panel import ENTRY, TILE

    asked = []

    class Session:
        library = _library_stub()

        def execute(self, request):
            if request["action"] == "shot_image":
                asked.append(int(request["start"]))
                time.sleep(0.01)
                return ""
            items = [dict(kind="shot", key=str(i), title=str(i), meta="", used=False, path="a.mp4", source="footage",
                          start=float(i), end=i + 1.0) for i in range(300)]
            return dict(category="media", items=items, total=300, offset=0, limit=300, groups=[], key="", kind="shot")

    with _panel(qt_app, Session(), size=(1200, 760), interval=0.002) as (panel, wait):
        panel.resize(1200, 760)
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


def test_a_marked_part_of_a_sound_plays_and_is_attached(tmp_path, qt_app):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QImage, QKeyEvent

    sound, wave = tmp_path / "hit.wav", tmp_path / "wave.png"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(sound)], check=True)
    picture = QImage(600, 160, QImage.Format.Format_RGB32)
    picture.fill(0)
    picture.save(str(wave))

    class Session:
        library = _library_stub()

        def execute(self, request):
            if request["action"] == "library_item":
                return dict(kind="sound", key=request["key"], image=str(wave), play="audio", media=str(sound))
            items = [dict(kind="sound", key=key, title=key, meta="", source="sounds", path=str(sound))
                     for key in ("hit", "[other")]
            return dict(category=request["category"], items=items, total=2, offset=0, limit=300, groups=[])

    with _panel(qt_app, Session(), size=(1200, 760), interval=0.005) as (panel, wait):
        panel.resize(1200, 760)
        preview, attached = panel.preview, []
        panel.attach.connect(lambda *words: attached.append(words))

        def press(widget, key, text, at):
            preview._seek(at)
            wait(lambda: preview.player.position() == at)
            qt_app.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text))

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

        # Crossing the old mark keeps only the newly chosen edge.
        press(panel, Qt.Key.Key_BracketLeft, "[", 2000)
        assert preview.marks == [2000, None] == preview.seek.marks
        press(panel, Qt.Key.Key_BracketRight, "]", 800)
        assert preview.marks == [None, 800] == preview.seek.marks
        assert preview.part() == (0.0, 0.8)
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


def test_a_slow_preview_does_not_hold_up_the_next_tab(qt_app):
    pytest.importorskip("PySide6.QtMultimedia")
    from threading import Event

    from clipflow.live.window.panels.library_panel import ENTRY

    release, asked = Event(), []

    class Session:
        library = _library_stub()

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

    with _panel(qt_app, Session(), timeout=10, interval=0.002) as (panel, wait):
        try:
            panel.open()
            wait(lambda: "library_item" in asked)
            for category in ("audio", "visual"):
                panel.choose(category)
                wait(lambda category=category: panel.list.count() == 1 and panel.list.item(0).data(ENTRY)["key"] == category)
            wait(lambda: panel.list.item(0).data(ENTRY).get("thumb") == "card.png")
            assert not release.is_set()
        finally:
            release.set()
        assert "library_warm" not in asked


def test_the_library_is_read_ahead_and_not_drawn_again(tmp_path, qt_app):
    from PySide6.QtGui import QImage

    from clipflow.live.window.panels.library_panel import ENTRY

    picture = tmp_path / "shot.png"
    image = QImage(64, 36, QImage.Format.Format_RGB32)
    image.fill(0x336699)
    image.save(str(picture))
    titles = ["one", "two"]

    class Session:
        library = _library_stub()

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

    with _panel(qt_app, Session(), size=(900, 600), timeout=10) as (panel, wait):
        def thumbs():
            return [panel.list.item(row).data(ENTRY).get("thumb") for row in range(panel.list.count())]

        panel.prepare()
        wait(lambda: panel.card)
        assert thumbs() == [None, None]
        panel.open()
        wait(lambda: thumbs() == [str(picture)] * 2)
        assert not panel.preview.picture.pixmap().isNull()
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


def test_page_buttons_show_only_where_there_is_a_page(qt_app):
    pytest.importorskip("PySide6.QtMultimedia")

    session = SimpleNamespace(library=_library_stub(), execute=lambda request: None)
    with _panel(qt_app, session) as (panel, _):
        panel.show()
        row = dict(kind="sound", key="a", title="a", meta="", path="", source="sounds")
        for offset, total, shown in ((0, 5, (False, True)), (2, 5, (True, True)), (4, 5, (True, False)),
                                     (0, 1, (False, False))):
            count = min(2, total - offset)
            panel.loaded(dict(category="media", items=[row] * count, total=total, offset=offset, limit=2, groups=[]))
            assert (panel.previous.isVisible(), panel.next.isVisible()) == shown
