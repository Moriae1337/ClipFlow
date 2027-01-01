"""Run with python -m benchmarks.live_versions. No access to user projects is needed."""

import argparse
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np
from benchmarks.segment_store import TrialStore

from clipflow.core.files import StagingDirectory, file_digest
from clipflow.editing.script_render import render_script
from clipflow.live.edits.versions import VERSIONS, publish, session_files

FPS = 24


def corpus(root: Path, height: int, count: int) -> list[Path]:
    """Generate moving textured frames with one cumulative single-frame edit per revision."""
    width = height * 16 // 9
    texture = np.random.default_rng(42).integers(0, 256, (height // 4, width // 4, 3), np.uint8)
    scene = cv2.resize(texture, (width, height), interpolation=cv2.INTER_CUBIC)
    changed: set[int] = set()

    def draw(i: int) -> np.ndarray:
        frame = np.roll(scene, (i * 2, i * 5), axis=(0, 1))
        cv2.circle(frame, (i * 13 % width, height // 2), height // 7, (40, 140, 255), -1)
        cv2.putText(frame, str(i), (55, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (240, 240, 240), 4)
        if i in changed:
            cv2.rectangle(frame, (0, 0), (width // 2, height // 2), (228, 46, 90), -1)
        return frame

    tone = root / "test.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=sample_rate=48000:duration={count * 2}",
                    "-c:a", "aac", "-b:a", "160k", str(tone)], check=True)
    output = root / "edit.mp4"
    paths = []
    for revision in range(count):
        i = (revision - 1) * 48 + 15
        if revision:
            changed.add(i)
        result = render_script(draw, 48 * count, output, audio=tone, fps=FPS, workers=1, crf=18,
                               changed=[(i, i + 1)] if revision else None)
        assert result["redrawn"] == (48 if revision else 48 * count)
        path = root / f"edit{revision}.mp4"
        output.rename(path)
        paths.append(path)
        print("render", revision, path.stat().st_size, flush=True)
    return paths


def wait(app: Any, ready: Callable[[], bool]) -> None:
    end = time.perf_counter() + 10
    while not ready():
        if time.perf_counter() > end:
            raise TimeoutError("Live did not display a frame")
        app.processEvents()
        time.sleep(0.001)


def elapsed(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def measure(app: Any, folder: Path, store: TrialStore | None, rounds: int, *, integrated: bool = False) -> dict:
    """Time LiveWindow selection through the first exact paused picture and continuous Qt playback."""
    from clipflow.live.window.main import LiveWindow

    files = store.files if store else session_files(folder)
    keys = json.loads((folder / VERSIONS).read_text(encoding="utf8"))
    timings: dict[str, list[float]] = {k: [] for k in ("hot", "old", "restore", "step", "fps", "video_fps", "ready")}

    class TrialWindow(LiveWindow):
        def version_keys(self) -> dict[str, int]:
            return {keys[item["path"].name]["key"]: i for i, item in enumerate(self.items)}

        def select(self, index: int, at: float | None = None) -> None:
            if store:
                store.open(self.items[index]["path"])
            super().select(index, at)

    root = folder.parent.parent
    cls = LiveWindow if integrated else TrialWindow
    window = cls(folder, root / "tmp", base=root, poll_ms=60000)
    window.storage.idle.setInterval(60000)  # Run maintenance explicitly between samples.
    player = window.player
    player.audio.setMuted(True)
    window.project.timer.stop()
    window.project.watcher.blockSignals(True)
    window.resize(1100, 720)
    window.show()
    count = len(files)

    def switch(index: int, label: str) -> None:
        path = list(files.values())[index]
        assert window.current["path"] != path
        if store:
            assert (path in store.hot) == (label == "hot")
        start = time.perf_counter()
        if store and label == "old":
            store.open(path, defer=True)
            timings["restore"].append(elapsed(start))
        window.select(index, at=1.25)
        reached: dict[str, float] = {}

        def loaded() -> bool:
            if window.current["path"] == path:
                if player.opening is None:
                    reached.setdefault("ready", elapsed(start))
                if window.view.still is not None and window.meta is not None and player.frame == 30:
                    reached.setdefault("exact", elapsed(start))
            return len(reached) == 2

        wait(app, loaded)
        timings[label].append(reached["exact"])
        if label == "old":
            timings["ready"].append(reached["ready"])
        assert window.meta["count"] == 48 * count and window.current["path"] == path
        wait(app, lambda: player.opening is None)
        start = time.perf_counter()
        player.show_frame(31)
        wait(app, lambda: player.stepping is None and player.frame == 31)
        timings["step"].append(elapsed(start))
        if store:
            store.trim()

    try:
        wait(app, lambda: window.meta is not None and player.opening is None)
        window.show_versions(files)
        for _ in range(rounds + 1):
            for index in (count - 2, count - 1):
                switch(index, "hot")
        timings["hot"] = timings["hot"][2:]
        timings["step"].clear()
        for i in range(rounds * 2):
            if integrated and i and i % (count - 2) == 0:
                from clipflow.live.edits.versions import compact
                compact(folder, protected={window.current["path"]}, trim_only=True)
            switch(i % (count - 2), "old")
        samples: list[tuple[float, int]] = []
        shown: list[float] = []

        def ready(frame: Any) -> None:
            if frame.isValid():
                samples.append((time.perf_counter(), frame.startTime()))

        player.sink.videoFrameChanged.connect(ready)
        player.feed.ready.connect(lambda image: shown.append(time.perf_counter()))
        for _ in range(3):
            samples.clear()
            shown.clear()
            player.toggle_play()
            wait(app, lambda: len(samples) >= 65 and len(shown) >= 45)
            player.pause()
            timings["fps"].append(round((len(shown) - 12) / (shown[-1] - shown[11]), 2))
            timings["video_fps"].append(round((len(samples) - 12) / (samples[-1][0] - samples[11][0]), 2))
            wait(app, lambda: not player.playing())
        if integrated:
            # Compare two already viewed cuts without changing the playhead between switches.
            timings["repeat"] = []
            for i in range(rounds * 2 + 2):
                index = count - 2 + i % 2
                path = list(files.values())[index]
                start = time.perf_counter()
                window.select(index, at=1.25)

                def displayed(path: Path = path) -> bool:
                    return (window.current["path"] == path and window.meta is not None
                            and window.view.still is not None and player.frame == 30)

                wait(app, displayed)
                if i >= 2:
                    timings["repeat"].append(elapsed(start))
                wait(app, lambda: player.opening is None)
        return timings
    finally:
        window.close()
        player.close()
        window.session.load.cache_clear()
        window.deleteLater()
        app.processEvents()


def sizes(root: Path) -> dict:
    """Measure logical bytes once per file identity, plus Windows allocation when available."""
    seen = set()
    result = dict(bytes=0, allocated=0, mp4=0, blocks=0, other=0)
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        info = path.stat()
        key = info.st_dev, info.st_ino
        if key in seen:
            continue
        seen.add(key)
        result["bytes"] += info.st_size
        if os.name == "nt":
            import ctypes
            import msvcrt

            with path.open("rb") as handle:
                info_buffer = (ctypes.c_longlong * 3)()
                native = ctypes.c_void_p(msvcrt.get_osfhandle(handle.fileno()))
                if not ctypes.windll.kernel32.GetFileInformationByHandleEx(native, 1, info_buffer, 24):
                    raise ctypes.WinError()
                result["allocated"] += info_buffer[0]
        else:
            result["allocated"] += info.st_blocks * 512
        group = "mp4" if path.suffix == ".mp4" else "blocks" if not path.suffix else "other"
        result[group] += info.st_size
    return result


def run(home: Path, height: int, count: int, rounds: int, integrated: bool = False) -> None:
    os.environ.update(QT_QPA_PLATFORM="offscreen", QT_LOGGING_RULES="qt.multimedia.*=false",
                      CLIPFLOW_SETTINGS=str(home / "settings.json"), CLIPFLOW_DATA_DIR=str(home / "data"),
                      CLIPFLOW_CACHE_DIR=str(home / "cache"), CLIPFLOW_OPEN_LIVE="0", CLIPFLOW_SKILLS="0")
    from PySide6.QtWidgets import QApplication

    from clipflow.live.window.main import quiet_ffmpeg

    app = QApplication.instance() or QApplication([])
    quiet_ffmpeg()
    inputs = corpus(home, height, count)
    baseline = home / "base/output/live"
    store = TrialStore(home / "trial")
    report: dict[str, Any] = dict(height=height, count=count, fps=FPS, frames=count * 48, crf=18)
    if integrated:
        from clipflow.live.edits.versions import compact, materialize

        live = home / "integrated/output/live"
        for source in inputs:
            for folder in (baseline, live):
                publish(source, folder, why="Compare the new timing.")
        start = time.perf_counter()
        report["archived"] = compact(live)
        report["archive_ms"] = elapsed(start)
        report["base_size"] = sizes(home / "base")
        report["adaptive_size"] = sizes(home / "integrated")
        print("storage", report, flush=True)
        for name, folder in (("base", baseline), ("adaptive", live)):
            samples = measure(app, folder, None, rounds, integrated=True)
            report[name] = {key: round(median(values), 3) for key, values in samples.items() if values}
            report[name + "_samples"] = samples
            print(name, report[name], flush=True)
        for source, path in zip(inputs, session_files(live).values(), strict=True):
            assert file_digest(source) == file_digest(materialize(path))
        compact(live, trim_only=True)
        report["after_browsing"] = sizes(home / "integrated")
        report["verified"] = len(inputs)
        print("RESULT", json.dumps(report), flush=True)
        return
    times: dict[str, list[float]] = {"base": [], "trial": []}
    archival = []
    for i, source in enumerate(inputs):
        why = f"Review the timing of version {i}."
        for name in (("base", "trial") if i % 2 == 0 else ("trial", "base")):
            start = time.perf_counter()
            if name == "trial":
                store.add(source, why, defer=True)
            else:
                publish(source, baseline, why=why)
            times[name].append(elapsed(start))
            if name == "trial":
                start = time.perf_counter()
                store.trim()
                if i >= store.capacity:
                    archival.append(elapsed(start))
        if i in (0, 1, 3, count - 1):
            report[str(i + 1)] = {name: sizes(home / name) for name in times}
    print("storage", report[str(count)], flush=True)
    assert len(session_files(baseline)) == len(store.files) == count
    for source, path in zip(inputs, store.files.values(), strict=True):
        assert file_digest(source) == file_digest(store.open(path))
    report["verified"] = count
    report["after_browsing"] = sizes(home / "trial")
    report["samples"] = {}
    for name, folder, trial in [("base", baseline, None), ("trial", store.live, store)]:
        print("measuring", name, flush=True)
        samples = measure(app, folder, trial, rounds)
        samples["publish"] = times[name]
        if trial:
            samples["archive"] = archival
        report["samples"][name] = samples
        report[name] = {key: round(median(values), 3) for key, values in samples.items() if values}
        print(name, report[name], flush=True)
    print("RESULT", json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, choices=[360, 720, 1080, 2160], default=1080)
    parser.add_argument("--count", type=int, choices=range(6, 31), default=12)
    parser.add_argument("--rounds", type=int, choices=range(2, 16), default=6)
    parser.add_argument("--integrated", action="store_true")
    args = parser.parse_args()
    Path("output").mkdir(exist_ok=True)
    with StagingDirectory("output", ".tmp-") as temp:
        run(Path(temp).resolve(), args.height, args.count, args.rounds, args.integrated)
