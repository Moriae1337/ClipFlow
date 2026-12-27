"""Replay a race revision through direct FFmpeg and ClipFlow."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

import cv2 as cv
import numpy as np

EDGES = (0, 27, 50, 67, 108, 135, 150, 185, 206, 226, 270)
CHANGES = [(67, 108), (150, 185)]
THREADS = os.cpu_count() or 2


def render(source: Path, root: Path, repeats: int) -> None:
    """Compare revision renders on 270 predecoded frames at 30 fps."""
    cap = cv.VideoCapture(str(source))
    frames = []
    for _ in range(270):
        ok, image = cap.read()
        if not ok:
            raise ValueError("Provide at least 270 frames.")
        frames.append(cv.resize(image, (640, 360), interpolation=cv.INTER_AREA))
    cap.release()
    cv.setNumThreads(THREADS)
    calls = []
    strength = 0.4

    def draw(n):
        calls.append(n)
        frame = frames[n]
        bloom = cv.GaussianBlur(cv.threshold(frame, 155, 255, cv.THRESH_TOZERO)[1], (0, 0), 5)
        grade = cv.addWeighted(frame, 0.98, bloom, 0.18, -3)
        for a, b in CHANGES:
            if a <= n < b:
                gain = strength * np.sin(np.pi * (n - a + 1) / (b - a + 1))
                hot = cv.threshold(grade, 180, 255, cv.THRESH_TOZERO)[1]
                trail = cv.blur(hot, (95, 3))
                return cv.addWeighted(grade, 1, trail, gain, 0)
        return grade

    def direct():
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "640x360",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-threads",
            str(THREADS),
            "-movflags",
            "+faststart",
            str(root / "direct.mp4"),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for n in range(270):
                proc.stdin.write(draw(n))
        if proc.returncode:
            raise RuntimeError("Direct encoding failed.")

    direct()
    original = [zlib.crc32(draw(n)) for n in range(270)]
    from clipflow.sdk import EditSources

    sdk = EditSources(".", __file__, fps=30)
    base = root / "base.mp4"
    updated = root / "updated.mp4"
    settings = dict(cuts=EDGES[1:-1], workers=1, crf=14)
    sdk.render(draw, 270, base, **settings)
    strength = 1.5
    expected = [zlib.crc32(draw(n)) for n in range(270)]
    affected = {n for a, b in CHANGES for n in range(a, b)}
    different = {n for n in range(270) if original[n] != expected[n]}
    assert different <= affected
    if not all(different.intersection(range(a, b)) for a, b in CHANGES):
        raise ValueError("Choose a clip with visible highlights in both passes.")
    samples = []
    for rep in range(repeats):
        for mode in ["direct", "sdk"] if rep % 2 == 0 else ["sdk", "direct"]:
            calls.clear()
            start = time.perf_counter()
            if mode == "direct":
                direct()
            else:
                report = sdk.render(draw, 270, updated, base=base, changed=CHANGES, **settings)
            elapsed = time.perf_counter() - start
            if mode == "sdk":
                assert report["redrawn"] == len(affected) and affected <= set(calls)
                for a, b in zip(EDGES, EDGES[1:]):
                    if (a, b) not in CHANGES:
                        assert sum(a <= n < b for n in calls) == 1
            samples.append(dict(path=mode, seconds=round(elapsed, 4), calls=len(calls)))
            print(samples[-1], flush=True)
    for a, b in zip(EDGES, EDGES[1:]):
        part = f"{a:07}-{b:07}.mp4"
        same = (root / ".base.parts" / part).read_bytes() == (root / ".updated.parts" / part).read_bytes()
        if (a, b) not in CHANGES:
            assert same
    for name in ["direct", "updated"]:
        cap = cv.VideoCapture(str(root / f"{name}.mp4"))
        for _ in range(270):
            assert cap.read()[0]
        assert not cap.read()[0]
        cap.release()
    medians = {
        key: statistics.median(r["seconds"] for r in samples if r["path"] == key) for key in ("direct", "sdk")
    }
    data = dict(threads=THREADS, samples=samples, medians=medians, redrawn=report["redrawn"])
    (root / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(medians, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat.")
    folder = Path("output/work")
    folder.mkdir(exist_ok=True, parents=True)
    render(args.source, Path(tempfile.mkdtemp(prefix="revision-", dir=folder)), args.repeats)
