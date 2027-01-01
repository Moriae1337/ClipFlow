"""Render the frame function of a Python edit in several processes and redraw only what changed.

The film is cut into short parts. Each process draws and encodes whole parts, which are then joined without
another encode. Parts stay in a hidden folder beside the video, so the next version can keep them.
"""

import json
import os
import pickle
import sys
import time
import zlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from multiprocessing import get_context, parent_process
from pathlib import Path
from shutil import copy2
from typing import Any, Callable, Iterable, Optional
from uuid import uuid4

import numpy as np

from clipflow.core import processes
from clipflow.core.files import StagingDirectory, file_digest, move_settled, write_json_atomic
from clipflow.core.hardware import available_memory

PART_FRAMES = 48
# A process with the pictures of one 1080p shot, plus its encoder, used 0.7 GB in a real edit.
WORKER_BYTES = 900_000_000
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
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


def _frame(draw: Callable[[int], np.ndarray], number: int, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Draw one frame and check its type, even size and, when given, its shape."""
    image = draw(number)
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Frame {number}: return a BGR uint8 image, height by width by 3.")
    if image.shape[0] % 2 or image.shape[1] % 2 or shape not in (None, image.shape):
        raise ValueError(f"Frame {number}: keep one even width and height for the whole film.")
    return np.ascontiguousarray(image)


def _encoder(path: Path, shape: tuple[int, ...], fps: str, crf: int, threads: int,
             size: tuple[int, int] | None) -> list[str]:
    """Return the FFmpeg command that turns raw BGR frames into one part."""
    scale = "out_color_matrix=bt709:out_range=tv"
    filters = f"scale={scale},format=yuv420p"
    if size and size != (shape[1], shape[0]):
        width, height = size
        filters = (f"scale={width}:{height}:force_original_aspect_ratio=increase:{scale},"
                   f"format=yuv420p,crop={width}:{height},setsar=1")
    return ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{shape[1]}x{shape[0]}",
            "-r", fps, "-i", "pipe:0", "-vf", filters,
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-threads", str(threads), str(path)]


def _boundary(frame: int, ratio: Fraction) -> int:
    """Round absolute script boundaries once so adjacent parts never accumulate timing error."""
    if frame == 0:
        return 0
    # Even a clip shorter than half an output frame must show its opening picture.
    return max(1, (2 * frame * ratio.numerator + ratio.denominator) // (2 * ratio.denominator))


def _draw_part(draw: Callable[[int], np.ndarray], span: Span, ordered: bool, path: Path, fps: str, crf: int,
               known: Optional[dict], size: tuple[int, int] | None, ratio: Fraction, threads: int) -> dict:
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
        if list(image.shape) == known["shape"] and zlib.crc32(image) == known["sample"]:
            return dict(known, kept=True)
    # Replaying the first frame would advance a stateful drawing twice.
    if known is None or sample != first:
        image = _frame(draw, first)
    shape, digest = image.shape, 0
    cursor = _boundary(first, ratio)
    with processes.feed(_encoder(path, shape, fps, crf, threads, size), f"Encoding frames {first}-{last} failed") as pipe:
        for number in range(first, last):
            if number > first:
                image = _frame(draw, number, shape)
            if number == sample:
                digest = zlib.crc32(image)
            end = _boundary(number + 1, ratio)
            for _ in range(cursor, end):
                pipe.write(image)
            cursor = end
    return dict(first=first, last=last, sample=digest, shape=list(shape), kept=False)


def _folder(video: Path) -> Path:
    """Return the hidden folder that keeps the parts of a video."""
    return video.parent / f".{video.stem}.parts"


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
            piece = folder / _name(span)
            if ({"sample", "shape", "sha256"} <= row.keys() and piece.is_file()
                    and not piece.is_symlink() and piece.resolve() == piece):
                parts[span] = row
        return parts
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _cache_files(folder: Path) -> list[Path]:
    """Only replace a cache whose entire contents belong to its manifest."""
    if not os.path.lexists(folder):
        return []
    if folder.resolve() != folder or not folder.is_dir():
        raise ValueError(f"Unexpected render cache path: {folder}")
    files = list(folder.iterdir())
    if not files:
        return []
    try:
        if any(not path.is_file() or path.is_symlink() for path in files):
            raise ValueError
        saved = json.loads((folder / "parts.json").read_text(encoding="utf8"))
        names = {_name((row["first"], row["last"])) for row in saved["parts"]} | {"parts.json"}
        if any(path.name not in names for path in files):
            raise ValueError
    except (OSError, TypeError, KeyError, ValueError) as error:
        raise ValueError(f"Unrecognized render cache contents in {folder}. Choose another output.") from error
    return files


def _publish_render(staging: Path, finished: Path, video: Path) -> None:
    """Restore the previous cache if the final video cannot be replaced."""
    folder = _folder(video)
    previous = _cache_files(folder)
    backup = folder.with_name(f".parts-backup-{uuid4().hex}")
    had_cache = folder.exists()
    if had_cache:
        move_settled(os.rename, folder, backup)
    try:
        move_settled(os.rename, staging, folder)
        try:
            move_settled(os.replace, finished, video)
        except BaseException:
            move_settled(os.rename, folder, staging)
            raise
    except BaseException:
        if had_cache:
            move_settled(os.rename, backup, folder)
        raise
    if had_cache:
        for path in previous:
            (backup / path.name).unlink()
        backup.rmdir()


@contextmanager
def _limited_threads(count: int) -> Iterator[None]:
    """Let new processes start their math libraries with fewer threads; the setting is read once on import."""
    before = {name: os.environ.get(name) for name in THREAD_LIMITS}
    os.environ.update(dict.fromkeys(THREAD_LIMITS, str(count)))
    try:
        yield
    finally:
        for name, value in before.items():
            os.environ.pop(name, None) if value is None else os.environ.__setitem__(name, value)


def _worker_count(jobs: int, wanted: Optional[int]) -> int:
    """Choose how many processes fit the free memory and half of the processor threads."""
    if wanted is not None:
        if type(wanted) is not int or wanted < 1:
            raise ValueError("Use at least one worker.")
        return min(wanted, jobs)
    memory = available_memory()
    room = max(1, memory // WORKER_BYTES) if memory else 4
    return max(1, min(jobs, room, 6, (os.cpu_count() or 2) // 2))


def _shareable(draw: Callable[[int], np.ndarray]) -> bool:
    """Tell whether another process can load `draw`: a function saved in a file, not a closure or typed-in code."""
    try:
        pickle.dumps(draw)
    except (AttributeError, TypeError, pickle.PicklingError):
        return False
    home = sys.modules.get(getattr(draw, "__module__", None) or type(draw).__module__)
    return Path(getattr(home, "__file__", None) or "<stdin>").is_file()


def _run_parts(draw: Callable[[int], np.ndarray], tasks: list[Callable[..., dict]], workers: int,
               completed: Callable[[dict], dict]) -> tuple[list[dict], int]:
    """Run every task, a prepared `_draw_part`, here or in other processes.

    Returns:
        The rows in task order and how many processes drew them.
    """
    threads = max(1, (os.cpu_count() or 2) // workers // 2)
    if workers == 1 or not _shareable(draw):
        return [completed(task(threads=os.cpu_count() or 2)) for task in tasks], 1
    rows: dict[int, dict] = {}
    with _limited_threads(threads), ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(task, threads=threads): i for i, task in enumerate(tasks)}
        try:
            for job in as_completed(jobs):
                rows[jobs[job]] = completed(job.result())
        except BrokenProcessPool as error:
            raise RuntimeError(
                "A drawing process stopped. Start the render under `if __name__ == \"__main__\":`; "
                "if it already is, memory ran out, so pass a smaller workers."
            ) from error
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return [rows[i] for i in range(len(tasks))], workers


def render_script(draw: Callable[[int], np.ndarray], frame_count: int, video: Path, *, fps: Any,
                  audio: Optional[Path] = None,
                  output_size: tuple[int, int] | None = None, output_fps: int | None = None,
                  cuts: Iterable[int] = (), together: Iterable[Span] = (), changed: Optional[Iterable[Span]] = None,
                  base: Optional[Path] = None, workers: Optional[int] = None, crf: int = 14,
                  progress: Optional[Callable[[int, int], None]] = None, keep_parts: bool = True) -> dict:
    """Draw every frame with `draw(number)` and publish the finished video.

    Args:
        draw: A function at the top level of a saved script. It returns a BGR uint8 image for any frame.
        frame_count: Number of frames on the script's fps grid.
        video: The MP4 to publish. An earlier one is replaced only on success.
        fps: Frames per second of `draw`, as a number, fraction or string such as "24000/1001".
        audio: A finished mix to add from the start of the film.
        output_size: Scale to fill this width and height, cropping excess at the center.
        output_fps: Encoded rate. All input ranges and draw indices stay on the script's fps grid.
        cuts: First frames of new shots, so one process loads the pictures of one shot.
        together: `[start, end)` ranges drawn in order by one process, for frames that use earlier ones.
        changed: `[start, end)` ranges to redraw; the rest is kept from `base`. Every kept part is still
            checked on one frame and redrawn when that frame differs.
        base: The earlier version to keep parts from; `video` itself by default.
        crf: H.264 quality, lower is better.
        progress: Called in the parent after each part with completed and total frames, including reused parts.
        keep_parts: Save a reusable cache. Disable only for a disposable output without a cache.

    Returns:
        `frames`, `redrawn` (how many of them were drawn again), `workers` and `seconds`.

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
    script_rate = Fraction(str(fps)).limit_denominator(1_000_000)
    rate = Fraction(output_fps) if output_fps else script_rate
    ratio = rate / script_rate
    total = _boundary(frame_count, ratio)
    parts = split_parts(frame_count, cuts, together)
    parts = [(a, b) for a, b in parts if _boundary(a, ratio) < _boundary(b, ratio)]
    if audio and not Path(audio).is_file():
        raise ValueError(f"No sound file at {audio}.")
    settings = dict(fps=str(rate), crf=crf)
    if output_size:
        settings["size"] = list(output_size)
    if ratio != 1:
        settings["ratio"] = str(ratio)
    if not keep_parts and os.path.lexists(_folder(video)):
        raise ValueError("Choose a separate preview path to preserve the existing edit cache.")
    source = _folder(Path(base).resolve() if base else video)
    known = {} if changed is None else _previous(source, settings)
    touched = [(int(a), int(b)) for a, b in changed or ()]
    if any(not 0 <= a < b <= frame_count for a, b in touched):
        raise ValueError("Give changed as [start, end) ranges inside the film.")
    video.parent.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(video.parent, ".render-") as temp:
        staging = Path(temp) / "parts"
        staging.mkdir()
        tasks: list[Callable[..., dict]] = []
        for span in parts:
            row = None if any(a < span[1] and span[0] < b for a, b in touched) else known.get(span)
            if row is not None:
                piece = staging / _name(span)
                copy2(source / _name(span), piece)
                if file_digest(piece) != row["sha256"]:
                    piece.unlink()
                    row = None
            tasks.append(partial(
                _draw_part, draw, span, any(a <= span[0] and span[1] <= b for a, b in together), staging / _name(span),
                str(rate), crf, row, output_size, ratio))
        ready = 0

        def completed(row: dict) -> dict:
            nonlocal ready
            ready += _boundary(row["last"], ratio) - _boundary(row["first"], ratio)
            if progress:
                progress(ready, total)
            return row

        rows, used = _run_parts(draw, tasks, _worker_count(len(tasks), workers), completed)
        if len({tuple(row["shape"]) for row in rows}) != 1:
            raise ValueError("Keep one width and height for the whole film.")
        silent = Path(temp) / "joined.mp4"
        if not _join_parts([staging / _name(span) for span in parts], silent, rate):
            raise RuntimeError("The drawn parts do not fit together; render again without changed.")
        finished = _add_sound(silent, audio, video.suffix, total / rate)
        silent.unlink(missing_ok=True)
        if keep_parts:
            for row in rows:
                if not row["kept"]:
                    row["sha256"] = file_digest(staging / _name((row["first"], row["last"])))
            write_json_atomic(staging / "parts.json", dict(
                settings=settings, parts=[{k: v for k, v in row.items() if k != "kept"} for row in rows]))
            _publish_render(staging, finished, video)
        else:
            move_settled(os.replace, finished, video)
    redrawn = sum(_boundary(row["last"], ratio) - _boundary(row["first"], ratio) for row in rows if not row["kept"])
    return dict(frames=total, redrawn=redrawn,
                workers=used, seconds=round(time.monotonic() - clock, 1))


def _join_parts(pieces: list[Path], output: Path, fps: int | Fraction) -> bool:
    """Join finished pictures without encoding them again.

    Every piece starts with a keyframe. Timestamps are renumbered from the project frame grid.

    Returns:
        `False` without an output when the pieces need one common encode.
    """
    import av

    def packets(path):
        with av.open(str(path)) as source:
            video = source.streams.video[0]
            found = [packet for packet in source.demux(video) if packet.size]
            header = (bytes(video.codec_context.extradata or b""), video.width, video.height, video.pix_fmt)
            origin = min(packet.pts for packet in found)
            order = [round((packet.pts - origin) * packet.time_base * fps) for packet in found]
            return header, found, order

    def check(path):
        """Return the codec header and decode delay for a copyable piece."""
        header, found, order = packets(path)
        if not header[0] or sorted(order) != list(range(len(order))) or not found[0].is_keyframe:
            return None
        return header, max(position - shown for position, shown in enumerate(order))

    with ThreadPoolExecutor(6, thread_name_prefix="join") as pool:
        checked = list(pool.map(check, dict.fromkeys(pieces)))
    if not checked or None in checked:
        return False
    headers, delays = zip(*checked)
    if len(set(headers)) != 1:
        return False
    delay = max(0, *delays)
    unit = Fraction(1, fps)
    with av.open(str(pieces[0])) as template, av.open(str(output), "w") as target:
        stream = target.add_stream_from_template(template.streams.video[0])
        stream.time_base = unit
        cursor = 0
        for piece in pieces:
            _, found, order = packets(piece)
            for position, (packet, shown) in enumerate(zip(found, order)):
                packet.stream, packet.time_base, packet.duration = stream, unit, 1
                packet.pts, packet.dts = cursor + shown, cursor + position - delay
                target.mux(packet)
            cursor += len(found)
    return True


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
