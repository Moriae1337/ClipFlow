"""Publish public review events for a specific desktop preview revision."""

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Optional

from clipflow.infrastructure.json_io import digest_json, write_json_atomic


def revision_key(path: Path) -> str:
    """Identify a published file or its original without reading video bytes."""
    info = path.stat()
    return digest_json([os.path.normcase(str(path.resolve())), info.st_ino, info.st_size, info.st_mtime_ns])


def link_snapshot(source: Path, snapshot: Path) -> None:
    """Associate later observations of this exact source with its newest snapshot."""
    write_json_atomic(snapshot.parent / f".origin-{revision_key(source)}.json", revision_key(snapshot))


def mark(
    folder: Path, key: str, seconds: float, action: str, note: str, point: Optional[list] = None
) -> None:
    """Write the latest public cue in video seconds with optional normalized image coordinates."""
    if not re.fullmatch("[a-f0-9]{64}", key) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Choose a valid preview and a nonnegative time in seconds.")
    if point is not None and (len(point) != 2 or not all(0 <= x <= 1 for x in point)):
        raise ValueError("Use relative point coordinates from 0 to 1.")
    marker = folder / f".agent-{key}.json"
    now = time.time()
    event = dict(seconds=seconds, action=action[:60], note=note[:400], point=point, updated=now)
    # Keep a short tail so a burst between two desktop refreshes can be followed in order.
    recent = []
    if not marker.is_symlink():
        try:
            previous = json.loads(marker.read_text(encoding="utf8"))
            tail = previous.pop("recent", [])
            if now <= previous["updated"] < now + 1:
                # Sequential writes can share a clock tick on Windows.
                event["updated"] = math.nextafter(previous["updated"], math.inf)
            recent = [cue for cue in [*tail[-30:], previous] if now - 5 <= cue["updated"] < event["updated"]]
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
    write_json_atomic(marker, {**event, "recent": recent})


def report(workspace, action: str, options: dict, result) -> None:
    """Reflect successful local media observations without affecting the tool outcome."""
    try:
        folder = workspace.root / "output/live"
        if not folder.is_dir() or folder.resolve() != folder:
            return
        path = workspace.video(options["baseline" if action == "compare" else "video"], allow_generated=True)
        key = revision_key(path)
        if path.parent != folder:
            alias = folder / f".origin-{key}.json"
            if not alias.is_file() or alias.is_symlink():
                return
            key = json.loads(alias.read_text(encoding="utf8"))
        if action == "segment":
            import av

            with av.open(str(path)) as video:
                stream = video.streams.video[0]
                frame = options.get("seed_frame", options.get("start_frame", 0))
                at = frame / float(stream.average_rate)
                point = None
                if options.get("box"):
                    x, y, right, bottom = options["box"]
                    point = [(x + right) / (2 * stream.width), (y + bottom) / (2 * stream.height)]
            mark(
                folder, key, at, "compose_layers.segment", f"Seed frame {frame}. Tracking the subject.", point
            )
            return
        if action == "compare":
            times = result["sampled_times"]
            note = f"{options['focus']} - {options['intent']}"
        else:
            if not any(item.type == "image" and item.data for item in result):
                return
            times = json.loads(result[0].text)["sampled_times"]
            note = "Sampled times (s): " + ", ".join(f"{t:.3f}" for t in times)
        mark(folder, key, times[-1], f"review_edit.{action}", note)
    except (
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        ZeroDivisionError,
        RuntimeError,
    ):
        # An absent viewer, stale mapping or malformed optional cue must never block editing.
        return
