"""Adaptive Live storage with genuine multi-GOP clips."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from clipflow.core.files import file_digest
from clipflow.live.edits import projects, versions
from clipflow.live.review import descriptions, feedback


@pytest.fixture
def clips(tmp_path: Path) -> list[Path]:
    result = []
    for i in range(4):
        path = tmp_path / f"part{i}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:d=5",
                        "-vf", f"drawbox=w=200:h=100:t=fill:c=red:enable=eq(n\\,{i + 1})",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", "24", "-keyint_min", "24",
                        "-sc_threshold", "0", "-threads", "2", str(path)], check=True)
        result.append(path)
    return result


def published(clips: list[Path], folder: Path) -> list[Path]:
    return [versions.publish(path, folder, why=f"Review this cut number {i}.") for i, path in enumerate(clips)]


def test_archive_restore_and_delete_preserve_versions(tmp_path: Path, clips: list[Path]) -> None:
    from clipflow.live.edits import project_files

    folder = tmp_path / "output/live"
    paths = published(clips, folder)
    before = versions.session_files(folder)
    feedback.add(folder, next(iter(before)), "First note", 0, 0, 0, 0)
    assert versions.compact(folder) == 2
    assert [p.exists() for p in paths] == [False, False, True, True]
    assert versions.session_files(folder) == before
    assert feedback.notes(folder)[0]["text"] == "First note"
    assert descriptions.read(paths[0]) == "Review this cut number 0."
    assert projects.scan(tmp_path)[0]["versions"] == 4
    for path, original in zip(paths, clips):
        assert file_digest(versions.materialize(path)) == file_digest(original)
    assert versions.session_files(folder) == before
    assert versions.compact(folder, protected={paths[0]}) == 1
    assert paths[0].exists() and not paths[1].exists()
    projects.announce(folder, title="New")
    later = published(clips[:1], folder)[0]
    project_files.delete(folder, "0.0", lambda p: bool(p.rename(tmp_path / "trash")))
    assert list(versions.session_files(folder).values()) == [later]
    assert not list(folder.glob(".cfv-*"))
    assert all(p.exists() for p in clips)


def test_not_profitable_or_cancelled(tmp_path: Path, clips: list[Path]) -> None:
    folder = tmp_path / "output/live"
    paths = published(clips, folder)
    assert versions.compact(folder, cancelled=lambda: True) == 0
    assert versions.compact(folder, protected={paths[1]}) == 0
    assert all(p.exists() for p in paths)
    other = tmp_path / "unique/live"
    for i in range(4):
        path = tmp_path / f"unique{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(clips[i]), "-vf", f"hue=h={i * 60}",
                        "-c:v", "libx264", "-preset", "veryfast", "-g", "24", str(path)], check=True)
        versions.publish(path, other, why="Change the entire grade.")
    assert versions.compact(other) == 0
    assert len(list(other.glob("*.mp4"))) == 4 and not list(other.glob(".cfv-*"))


def test_damaged_archive_does_not_hide_or_replace_any_version(tmp_path: Path, clips: list[Path]) -> None:
    folder = tmp_path / "output/live"
    paths = published(clips, folder)
    before = versions.revisions(folder)
    assert versions.compact(folder) == 2
    row = json.loads((folder / versions.VERSIONS).read_text())[paths[0].name]
    archive = folder / (".cfv-" + row["key"])
    block = next(p for p in archive.iterdir() if len(p.name) == 64)
    os.replace(clips[0], block)
    with pytest.raises(ValueError):
        versions.materialize(paths[0])
    assert not paths[0].exists() and versions.revisions(folder) == before
    assert file_digest(versions.materialize(paths[1])) == file_digest(clips[1])



def test_real_window_idle_archive_and_switch(tmp_path: Path, clips: list[Path], monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtWidgets import QApplication

    from tests.live.test_window import _live_window, _wait

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    paths = published(clips, folder)
    before = versions.revisions(folder)
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta is not None)
        assert _wait(lambda: not paths[0].exists() and not paths[1].exists(), seconds=9)
        assert window.versions.count() == 4
        window.select(0, at=0.5)
        assert _wait(lambda: window.current["path"] == paths[0] and window.meta and window.view.still is not None)
        assert window.player.frame == 12 and file_digest(paths[0]) == file_digest(clips[0])
        window.comparison.toggle()
        assert _wait(lambda: paths[1].is_file() and window.comparison.followers
                     and window.comparison.followers[0].view.still is not None)
        assert versions.revisions(folder) == before
        window.comparison.end()
        window.select(2)
        window.select(3)
        assert _wait(lambda: window.current["path"] == paths[3] and window.meta is not None)



def test_hover_prepares_without_switching_and_play_cancels_maintenance(tmp_path: Path, clips: list[Path],
                                                                    monkeypatch) -> None:
    import threading

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtWidgets import QApplication

    from clipflow.live.window import storage
    from tests.live.test_window import _live_window, _wait

    folder = tmp_path / "output/live"
    rows = published(clips, folder)
    assert versions.compact(folder) == 2
    started, cancelled = threading.Event(), threading.Event()

    def track(*args, **kwargs):
        started.set()
        for _ in range(500):
            if kwargs["cancelled"]():
                cancelled.set()
                break
            cancelled.wait(0.01)
        return 0

    monkeypatch.setattr(storage, "compact", track)
    app = QApplication.instance() or QApplication([])
    with _live_window(app, tmp_path, folder) as window:
        window.player.audio.setMuted(True)
        assert _wait(lambda: window.meta and window.player.opening is None)
        window.versions.showPopup()
        window.versions.highlighted.emit(0)
        assert _wait(lambda: rows[0].exists(), 2)
        window.versions.hidePopup()
        assert window.current["path"] == rows[-1]
        window.storage.idle.setInterval(50)
        window.storage.touch(changed=True)
        assert _wait(started.is_set)
        window.player.toggle_play()
        assert _wait(cancelled.is_set, 2)
        assert _wait(lambda: window.player.media.position() > 100)
        window.player.pause()


def test_missing_ledger_entry_recovers_archived_identity(tmp_path: Path, clips: list[Path]) -> None:
    folder = tmp_path / "output/live"
    paths = published(clips, folder)
    before = versions.revisions(folder)
    assert versions.compact(folder) == 2
    ledger = folder / versions.VERSIONS
    rows = json.loads(ledger.read_text())
    del rows[paths[0].name]
    ledger.write_text(json.dumps(rows))
    assert versions.revisions(folder) == before
    assert file_digest(versions.materialize(paths[0])) == file_digest(clips[0])


def test_cold_frame_access_reads_only_needed_blocks(clips: list[Path], tmp_path: Path, monkeypatch) -> None:
    from contextlib import closing

    import numpy as np

    from clipflow.live.media import FrameIndex

    folder = tmp_path / "output/live"
    path = published(clips, folder)[0]
    assert versions.compact(folder) == 2
    reads = set()
    original = Path.read_bytes

    def read(block: Path) -> bytes:
        if block.parent.name.startswith(".cfv-"):
            reads.add(block.name)
        return original(block)

    monkeypatch.setattr(Path, "read_bytes", read)
    with closing(FrameIndex(clips[0])) as normal, closing(FrameIndex(path)) as cold:
        assert cold.metadata() == normal.metadata()
        assert np.array_equal(cold.pixels(2), normal.pixels(2))
        assert 0 < len(reads) < len(list(folder.glob(".cfv-*/" + "?" * 64))) // 2
        for index in (3, 71, 118, 0, 58):
            assert np.array_equal(cold.pixels(index), normal.pixels(index))
    assert not path.exists()


def test_legacy_archive_without_timeline(clips: list[Path], tmp_path: Path) -> None:
    from contextlib import closing

    import numpy as np

    from clipflow.live.media import FrameIndex

    folder = tmp_path / "output/live"
    path = published(clips, folder)[0]
    assert versions.compact(folder) == 2
    manifest = versions.storage_files(path)[0] / "recipe.json"
    recipe = json.loads(manifest.read_text())
    del recipe["timeline"]
    manifest.write_text(json.dumps(recipe))
    with closing(FrameIndex(clips[0])) as normal, closing(FrameIndex(path)) as cold:
        assert normal.pts == cold.pts
        assert np.array_equal(normal.pixels(79), cold.pixels(79))
    assert not path.exists()


@pytest.mark.parametrize("superseded", [False, True])
def test_cold_seek_overlaps_restore(clips: list[Path], tmp_path: Path, monkeypatch, superseded: bool) -> None:
    import threading

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtWidgets import QApplication

    from clipflow.live.media import FrameIndex
    from clipflow.live.window import storage
    from tests.live.test_window import _live_window, _wait

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    files = published(clips, folder)
    assert versions.compact(folder) == 2
    decoded = threading.Event()
    resume = threading.Event()
    original = FrameIndex.pixels

    def pixels(clock, index, *args, **kwargs):
        value = original(clock, index, *args, **kwargs)
        if clock.path == files[0] and index == 12 and value is not None:
            decoded.set()
        return value

    def delayed(path):
        assert resume.wait(5)
        return versions.materialize(path)

    monkeypatch.setattr(FrameIndex, "pixels", pixels)
    monkeypatch.setattr(storage, "materialize", delayed)
    with _live_window(app, tmp_path, folder) as window:
        assert _wait(lambda: window.meta and window.player.opening is None)
        try:
            window.select(0, at=0.5)
            assert _wait(decoded.is_set, 2)
            assert not files[0].exists() and window.current["path"] == files[-1]
            if superseded:
                window.select(2)
        finally:
            resume.set()
        if superseded:
            assert _wait(lambda: files[0].exists() and window.meta and not window.storage.read.pool.activeThreadCount())
            assert window.current["path"] == files[2]
            return
        assert _wait(lambda: window.current["path"] == files[0] and window.view.still is not None)
        assert window.player.frame == 12


def test_gpu_failure_retries_exact_seek_on_cpu(clips: list[Path], monkeypatch) -> None:
    from contextlib import closing

    import numpy as np

    from clipflow.live import media

    original = media._open_movie
    attempts = []

    def open_movie(path, **options):
        if options.get("hwaccel") is not None:
            attempts.append(path)
            raise RuntimeError("Video device unavailable")
        return original(path, **options)

    monkeypatch.setattr(media, "_open_movie", open_movie)
    monkeypatch.setattr(media, "_cuda_ready", lambda: True)
    with closing(media.FrameIndex(clips[0])) as clock, closing(media.FrameIndex(clips[0])) as reference:
        clock._gpu = True
        for index in (30, 31, 0, 118):
            assert np.array_equal(clock.pixels(index), reference.pixels(index))
        assert attempts == [clips[0]]


def test_fast_mp4_probe_keeps_exact_frames(clips: list[Path]) -> None:
    from contextlib import closing

    import av
    import numpy as np

    from clipflow.live.media import FrameIndex

    with av.open(str(clips[0])) as movie, closing(FrameIndex(clips[0])) as clock:
        for index, frame in enumerate(movie.decode(video=0)):
            assert clock.pts[index] == frame.pts
            if index in (0, 23, 30, 119):
                assert np.array_equal(clock.pixels(index), frame.to_ndarray(format="bgr24"))



def test_play_requested_while_exact_picture_is_ahead_of_qt(tmp_path: Path, clips: list[Path], monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtWidgets import QApplication

    from tests.live.test_window import _live_window, _wait

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "output/live"
    published(clips, folder)
    with _live_window(app, tmp_path, folder) as window:
        player = window.player
        assert _wait(lambda: window.meta and player.opening is None)
        window.select(1, at=0.5)
        assert _wait(lambda: window.view.still is not None and player.opening is None)
        player.opening, player.loading = (500, False), True
        player.toggle_play()
        player._status(QMediaPlayer.MediaStatus.LoadedMedia)
        assert window.view.still is None
        assert _wait(lambda: player.playing() and player.media.position() > 550)
        player.pause()
        window.select(2, at=0.5)
        assert _wait(lambda: window.view.still is not None and player.opening is None)
        player.scrub(1500)
        assert _wait(lambda: player.media.position() >= 1450 and window.view.still is None)



def test_wake_driver_outside_live(tmp_path: Path, monkeypatch) -> None:
    from clipflow.core import processes
    from clipflow.live import media

    calls = []
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    tool = tmp_path / "System32/nvidia-smi.exe"
    tool.parent.mkdir()
    tool.touch()
    monkeypatch.setattr(processes, "run", lambda command, **opts: calls.append((command, opts)))
    media._wake_nvidia()
    assert len(calls) == 1 and calls[0][0][0] == str(tool)
    assert calls[0][1]["timeout"] <= 10
    assert calls[0][1]["creationflags"] == processes.HIDDEN


def test_driver_not_ready_uses_cpu(clips: list[Path], monkeypatch) -> None:
    from concurrent.futures import Future
    from contextlib import closing

    from clipflow.live import media

    pending = Future()
    monkeypatch.setattr(media, "warm_cuda", lambda: pending)
    with closing(media.FrameIndex(clips[0])) as clock:
        clock._gpu = True
        assert clock.pixels(30) is not None
        assert not clock._hardware and not pending.done()


def test_interrupted_comparison_leaves_no_partial_cache(tmp_path: Path, clips: list[Path]) -> None:
    from clipflow.live.review.version_changes import picture_changes

    folder = tmp_path / "output/live"
    paths = published(clips, folder)
    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 4

    assert picture_changes(paths[0], paths[1], cancelled) is None
    assert checks == 4 and not list(folder.glob(".diff-*.json"))
    assert picture_changes(paths[0], paths[1]) is not None
    assert len(list(folder.glob(".diff-*.json"))) == 1
