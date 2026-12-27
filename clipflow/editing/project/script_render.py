"""Render the frame function of a Python edit in several processes and redraw only what changed.

The film is cut into short parts. Each process draws and encodes whole parts, which are then joined without
another encode. Parts stay in a hidden folder beside the video, so the next version can keep them.
"""

import json
import os
import pickle
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from multiprocessing import get_context, parent_process
from pathlib import Path
from shutil import copy2
from typing import Any, Callable, Iterable, Optional

import numpy as np

from clipflow.core import processes
from clipflow.core.files import move_settled, write_json_atomic
from clipflow.core.hardware import available_memory
from clipflow.editing.project.project_join import copy_pieces

PART_FRAMES = 48
# A process with the pictures of one 1080p shot, plus its encoder, used 0.7 GB in a real edit.
WORKER_BYTES = 900_000_000
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
Span = tuple[int, int]


def split_parts(frame_count: int, cuts: Iterable[int] = (), together: Iterable[Span] = ()) -> list[Span]:
    """Divide `[0, frame_count)` into short parts that start at cuts and never divide a `together` range."""
    kept = [(int(a), int(b)) for a, b in together]
    if any(not 0 <= a < b <= frame_count for a, b in kept):
        raise ValueError("Give together as [start, end) ranges inside the film.")
    edges = {0, frame_count, *(int(c) for c in cuts if 0 < c < frame_count), *(x for span in kept for x in span)}
    whole = sorted(edges)
    for a, b in zip(whole, whole[1:]):
        pieces = -(-(b - a) // PART_FRAMES)
        edges.update(a + (b - a) * i // pieces for i in range(pieces))
    points = sorted(x for x in edges if not any(a < x < b for a, b in kept))
    return list(zip(points, points[1:]))


def _frame(draw, number, shape=None) -> np.ndarray:
    image = draw(number)
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Frame {number}: return a BGR uint8 image, height by width by 3.")
    if image.shape[0] % 2 or image.shape[1] % 2 or shape not in (None, image.shape):
        raise ValueError(f"Frame {number}: keep one even width and height for the whole film.")
    return np.ascontiguousarray(image)


def _encoder(path: Path, shape, fps: str, crf: int, threads: int) -> list[str]:
    return ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{shape[1]}x{shape[0]}",
            "-r", fps, "-i", "pipe:0", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-threads", str(threads), str(path)]


def _draw_part(draw, span: Span, ordered: bool, path: Path, fps: str, crf: int, known: Optional[dict],
               collect: Optional[Callable[[], list]], threads: int) -> dict:
    """Draw and encode one part, or keep the known one when its sample frame still looks the same.

    Args:
        ordered: Frames may use earlier ones of the part, so only the first can be drawn alone.
        known: The row of this part in the previous version; its file is already at `path`.
    """
    import cv2

    # The script may have chosen its own number on import; all processes share one processor.
    cv2.setNumThreads(threads)
    first, last = span
    sample = first if ordered else (first + last) // 2
    if known is not None:
        image = _frame(draw, sample)
        if zlib.crc32(image) == known["sample"]:
            return dict(known, kept=True)
    # Replaying the first frame would advance a stateful drawing twice.
    if known is None or sample != first:
        image = _frame(draw, first)
    shape, digest = image.shape, 0
    process: Any = processes.popen(_encoder(path, shape, fps, crf, threads), stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for number in range(first, last):
            if number > first:
                image = _frame(draw, number, shape)
            if number == sample:
                digest = zlib.crc32(image)
            process.stdin.write(image)
        process.stdin.close()
        problem = process.stderr.read().decode(errors="replace")
        if process.wait():
            raise RuntimeError(f"Encoding frames {first}-{last} failed: {problem[-1000:]}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stderr.close()
    return dict(first=first, last=last, sample=digest, shape=list(shape), notes=collect() if collect else [], kept=False)


def _folder(video: Path) -> Path:
    return video.parent / f".{video.stem}.parts"


def script_cuts(video: Path) -> Optional[dict]:
    """Read declared shot starts for this render, excluding worker and cache boundaries."""
    path = _folder(video) / "parts.json"
    try:
        if path.parent.is_symlink() or path.is_symlink() or path.stat().st_size > 16_777_216:
            return None
        saved = json.loads(path.read_text(encoding="utf-8"))
        info = video.stat()
        if saved["video"] != [info.st_size, info.st_mtime_ns]:
            return None
        frames, cuts = saved["frames"], saved["cuts"]
        rate = Fraction(saved["settings"]["fps"])
        if (type(frames) is int and frames > 0 and rate > 0 and isinstance(cuts, list) and cuts
                and all(type(c) is int and 0 < c < frames for c in cuts) and cuts == sorted(set(cuts))):
            return dict(frames=frames, fps=float(rate), cuts=cuts)
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError):
        pass
    return None


def _name(span: Span) -> str:
    return f"{span[0]:07}-{span[1]:07}.mp4"


def _previous(folder: Path, settings: dict) -> dict[Span, dict]:
    """Read the parts of an earlier version made with the same settings."""
    try:
        saved = json.loads((folder / "parts.json").read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            return {}
        parts = {}
        for row in saved["parts"]:
            span = row["first"], row["last"]
            if {"sample", "shape", "notes"} <= row.keys() and (folder / _name(span)).is_file():
                parts[span] = row
        return parts
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _clear(folder: Path) -> None:
    """Remove a parts folder; it holds only files this module wrote."""
    if folder.is_dir():
        for item in folder.iterdir():
            item.unlink()
        folder.rmdir()


@contextmanager
def _limited_threads(count: int):
    """Let new processes start their math libraries with fewer threads; the setting is read once on import."""
    before = {name: os.environ.get(name) for name in THREAD_LIMITS}
    os.environ.update(dict.fromkeys(THREAD_LIMITS, str(count)))
    try:
        yield
    finally:
        for name, value in before.items():
            os.environ.pop(name, None) if value is None else os.environ.__setitem__(name, value)


def _worker_count(jobs: int, wanted: Optional[int]) -> int:
    if wanted is not None:
        if type(wanted) is not int or wanted < 1:
            raise ValueError("Use at least one worker.")
        return min(wanted, jobs)
    memory = available_memory()
    room = max(1, memory // WORKER_BYTES) if memory else 4
    return max(1, min(jobs, room, 6, (os.cpu_count() or 2) // 2))


def _shareable(draw) -> bool:
    """Tell whether another process can load `draw`: a function saved in a file, not a closure or typed-in code."""
    try:
        pickle.dumps(draw)
    except (AttributeError, TypeError, pickle.PicklingError):
        return False
    home = sys.modules.get(getattr(draw, "__module__", None) or type(draw).__module__)
    return Path(getattr(home, "__file__", None) or "<stdin>").is_file()


def _run_parts(draw, tasks: list[Callable[..., dict]], workers: int) -> tuple[list[dict], int]:
    """Run every task, a prepared `_draw_part`, here or in other processes.

    Returns:
        The rows in task order and how many processes drew them.
    """
    threads = max(1, (os.cpu_count() or 2) // workers // 2)
    if workers == 1 or not _shareable(draw):
        return [task(threads=os.cpu_count() or 2) for task in tasks], 1
    rows: dict[int, dict] = {}
    with _limited_threads(threads), ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(task, threads=threads): i for i, task in enumerate(tasks)}
        try:
            for job in as_completed(jobs):
                rows[jobs[job]] = job.result()
        except BrokenProcessPool as error:
            raise RuntimeError(
                "A drawing process stopped. Start the render under `if __name__ == \"__main__\":`; "
                "if it already is, memory ran out, so pass a smaller workers."
            ) from error
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return [rows[i] for i in range(len(tasks))], workers


def render_script(draw: Callable[[int], np.ndarray], frame_count: int, video: Path, *, fps, audio: Optional[Path] = None,
                  cuts: Iterable[int] = (), together: Iterable[Span] = (), changed: Optional[Iterable[Span]] = None,
                  base: Optional[Path] = None, workers: Optional[int] = None, crf: int = 14,
                  collect: Optional[Callable[[], list]] = None) -> dict:
    """Draw every frame with `draw(number)` and publish the finished video.

    Args:
        draw: A function at the top level of a saved script. It returns a BGR uint8 image for any frame.
        cuts: First frames of new shots, so one process loads the pictures of one shot.
        together: `[start, end)` ranges drawn in order by one process, for frames that use earlier ones.
        changed: `[start, end)` ranges to redraw; the rest is kept from `base`. Every kept part is still
            checked on one frame and redrawn when that frame differs.
        base: The earlier version to keep parts from; `video` itself by default.
        crf: H.264 quality, lower is better.
        collect: Called in the drawing process after each part; its JSON rows are kept with the part.

    Returns:
        `frames`, `redrawn` (how many of them were drawn again), `workers`, `seconds` and `notes`.

    Raises:
        ValueError: A wrong range or picture format.
        RuntimeError: A drawing process or the encoder failed; an existing `video` stays as it was.
    """
    if parent_process() is not None:
        raise RuntimeError("Start the render under `if __name__ == \"__main__\":`.")
    clock = time.monotonic()
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("Give a positive number of frames.")
    video, together = Path(video).resolve(), [(first, stop) for first, stop in together]
    rate = Fraction(str(fps)).limit_denominator(1_000_000)
    cuts = sorted({int(c) for c in cuts if 0 < c < frame_count})
    parts = split_parts(frame_count, cuts, together)
    if audio and not Path(audio).is_file():
        raise ValueError(f"No sound file at {audio}.")
    settings = dict(fps=str(rate), crf=crf)
    source = _folder(Path(base).resolve() if base else video)
    known = {} if changed is None else _previous(source, settings)
    touched = [(int(a), int(b)) for a, b in changed or ()]
    if any(not 0 <= a < b <= frame_count for a, b in touched):
        raise ValueError("Give changed as [start, end) ranges inside the film.")
    folder, staging = _folder(video), video.parent / f".{video.stem}.parts-new"
    _clear(staging)
    staging.mkdir(parents=True)
    tasks: list[Callable[..., dict]] = []
    for span in parts:
        row = None if any(a < span[1] and span[0] < b for a, b in touched) else known.get(span)
        if row is not None:
            copy2(source / _name(span), staging / _name(span))
        tasks.append(partial(
            _draw_part, draw, span, any(a <= span[0] and span[1] <= b for a, b in together), staging / _name(span),
            str(rate), crf, row, collect))
    try:
        rows, used = _run_parts(draw, tasks, _worker_count(len(tasks), workers))
        if len({tuple(row["shape"]) for row in rows}) != 1:
            raise ValueError("Keep one width and height for the whole film.")
        silent = staging / "joined.mp4"
        if not copy_pieces([staging / _name(span) for span in parts], silent, rate):
            raise RuntimeError("The drawn parts do not fit together; render again without changed.")
        finished = _add_sound(silent, audio, video.suffix, frame_count / rate)
        silent.unlink(missing_ok=True)
        info = finished.stat()
        write_json_atomic(staging / "parts.json", dict(
            video=[info.st_size, info.st_mtime_ns], frames=frame_count, cuts=cuts,
            settings=settings, parts=[{k: v for k, v in row.items() if k != "kept"} for row in rows]))
        _clear(folder)  # Old parts must never stay beside a new video.
        move_settled(os.replace, finished, video)
        move_settled(os.replace, staging, folder)
    finally:
        _clear(staging)
    return dict(frames=frame_count, redrawn=sum(row["last"] - row["first"] for row in rows if not row["kept"]),
                workers=used, seconds=round(time.monotonic() - clock, 1), notes=[n for row in rows for n in row["notes"]])


def _add_sound(silent: Path, audio: Optional[Path], suffix: str, seconds: Fraction) -> Path:
    """Write the complete film beside the joined parts and return its path."""
    staged = silent.with_name("finished" + suffix)
    sound = ["-i", str(Path(audio).resolve())] if audio else []
    # Sound taken from an earlier version is encoded already.
    encode = ["copy"] if audio and Path(audio).suffix.lower() in (".mp4", ".m4a", ".aac") else ["aac", "-b:a", "320k"]
    codec = ["-map", "1:a:0", "-c:a", *encode, "-t", f"{float(seconds):.6f}"] if audio else []
    result = processes.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(silent), *sound, "-map", "0:v:0", *codec,
                            "-c:v", "copy", "-movflags", "+faststart", str(staged)], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Could not finish the video: {result.stderr[-1000:]}")
    return staged
