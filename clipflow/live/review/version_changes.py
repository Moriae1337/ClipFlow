"""Find where the picture of one published version differs from another.

Both videos are compared as small grey thumbnails. That shows where they differ, not what changed or why, and
ignores sound.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from clipflow.core.files import write_json_atomic
from clipflow.live.edits.versions import materialize, revision_key

if TYPE_CHECKING:
    import numpy as np

SIZE = (64, 36)  # Thumbnail width and height: small enough to ignore compression noise and scaling.
RATE = 12.0  # Samples per second.
PIXEL = 18  # A thumbnail pixel whose grey level moved more than this (of 255) counts as changed.
SHARE = 0.03  # A moment differs when more than this share of its pixels changed.
GAP = 0.25  # Seconds of sameness that still join two differing spans into one.
VERSION = 1  # Bump when the comparison changes, so cached results are recomputed.


def thumbnails(video: Path, cancelled: Callable[[], bool] = lambda: False) -> tuple[np.ndarray, np.ndarray]:
    """Decode grey thumbnails about every `1 / RATE` seconds.

    Returns:
        Presentation times in seconds and an array of shape (count, height, width).
    """
    import av
    import cv2
    import numpy as np

    times, pictures = [], []
    next_time = 0.0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if cancelled():
                raise InterruptedError("Comparison superseded")
            if frame.time is None or frame.time + 1e-6 < next_time:
                continue
            grey = frame.to_ndarray(format="gray")
            pictures.append(cv2.resize(grey, SIZE, interpolation=cv2.INTER_AREA))
            times.append(float(frame.time))
            next_time = frame.time + 1 / RATE
    if not pictures:
        return np.zeros(0), np.zeros((0, SIZE[1], SIZE[0]), np.uint8)
    return np.array(times), np.stack(pictures)


def differing(old: tuple[np.ndarray, np.ndarray], new: tuple[np.ndarray, np.ndarray]) -> list[dict]:
    """Spans of `new` (output seconds) whose picture differs from `old` at the same moment."""
    import numpy as np

    old_times, old_pictures = old
    new_times, new_pictures = new
    if not len(new_times):
        return []
    step = float(np.median(np.diff(new_times))) if len(new_times) > 1 else 1 / RATE
    end_old = float(old_times[-1]) + step if len(old_times) else 0.0
    marks: list[tuple[float, Optional[float]]] = []  # (time, share of changed pixels or None past the old version's end)
    for at, picture in zip(new_times, new_pictures):
        if at > end_old or not len(old_times):
            marks.append((at, None))
            continue
        index = int(np.clip(np.searchsorted(old_times, at + 1e-6) - 1, 0, len(old_times) - 1))
        moved = np.abs(picture.astype(np.int16) - old_pictures[index].astype(np.int16)) > PIXEL
        marks.append((at, float(moved.mean())))
    spans: list[dict] = []
    for at, share in marks:
        if share is not None and share <= SHARE:
            continue
        beyond = share is None
        last = spans[-1] if spans else None
        if last and last["beyond"] == beyond and at - last["end"] <= GAP + 1e-6:
            last["end"] = float(at + step)
            last["peak"] = max(last["peak"], share or 1.0)
        else:
            spans.append(dict(start=float(at), end=float(at + step), peak=share or 1.0, beyond=beyond))
    found = []
    for span in spans:
        if span["beyond"]:
            text = "only in this version: longer than the previous one"
            action = "added"
        else:
            text = f"picture differs, up to {round(span['peak'] * 100)}% of the frame"
            action = "changed"
        found.append(dict(start=round(span["start"], 3), end=round(span["end"], 3), action=action, text=text))
    if len(old_times) and old_times[-1] > new_times[-1] + step:
        at = float(new_times[-1] + step)
        found.append(dict(start=round(at, 3), end=round(at, 3), action="removed",
                          text=f"shorter: the previous version ran {old_times[-1] + step - at:.2f}s longer"))
    return found


def picture_changes(old: Path, new: Path, cancelled: Callable[[], bool] = lambda: False) -> Optional[list[dict]]:
    """Cached picture comparison of two snapshot files in the same folder, or None if they cannot be read."""
    try:
        cache = new.parent / f".diff-{revision_key(old)[:16]}-{revision_key(new)[:16]}.json"
        if cache.is_file() and not cache.is_symlink():
            data = json.loads(cache.read_text(encoding="utf8"))
            if data.get("version") == VERSION:
                return data["changes"]
        if cancelled():
            return None
        previous = thumbnails(materialize(old), cancelled)
        if cancelled():
            return None
        found = differing(previous, thumbnails(materialize(new), cancelled))
        if cancelled():
            return None
        write_json_atomic(cache, dict(version=VERSION, changes=found))
        return found
    except (OSError, ValueError, LookupError):
        return None
    except Exception as error:
        if type(error).__module__.startswith("av"):
            return None
        raise
