"""Mark where in a video the agent works, so the player can show it."""

import json
import math
import re
import time
from pathlib import Path
from typing import Optional

from clipflow.core.files import write_json_atomic
from clipflow.live.edits.identity import target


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


def report(workspace, route: str, options: dict):
    """Reflect successful media observations on their own video clock."""
    try:
        folder = workspace.root / "output/live"
        if not folder.is_dir() or folder.resolve() != folder:
            return None
        if route not in ("prepare_audio.separate", "edit_visuals.segment"):
            return None
        source = options["path" if route == "prepare_audio.separate" else "video"]
        match = target(workspace, folder, source)
        if not match:
            return None
        path, key = match
        point = None
        if route == "edit_visuals.segment":
            import av

            with av.open(str(path)) as video:
                stream = video.streams.video[0]
                frame = options["seed_frame"]
                at = frame / float(stream.average_rate)
                if options.get("box"):
                    x, y, right, bottom = options["box"]
                    point = [(x + right) / (2 * stream.width), (y + bottom) / (2 * stream.height)]
            note = f"Frame {frame} on the published video."
        else:
            at = options["start"]
            note = f"Range {at:.3f} to {options['end']:.3f} seconds."
        mark(folder, key, at, route, note, point)
        return key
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
        # Optional observations must never block editing.
        return None
