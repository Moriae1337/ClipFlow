"""Publish public review events for a specific desktop preview revision."""

import json
import math
import os
import re
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

from clipflow.infrastructure.json_io import digest_json, write_json_atomic

# Capture the originating call when work outlives MCP dispatch.
worker_completed: ContextVar = ContextVar("worker_completed", default=None)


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


def target(workspace, folder, reference):
    """Return the immutable preview key only when the exact input was published."""
    path = workspace.video(reference, allow_generated=True)
    key = revision_key(path)
    if path.parent != folder:
        alias = folder / f".origin-{key}.json"
        if not alias.is_file() or alias.is_symlink():
            return None
        key = json.loads(alias.read_text(encoding="utf8"))
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        return None
    return path, key


def report(workspace, action: str, options: dict, result):
    """Reflect successful media observations on their own video clock."""
    try:
        folder = workspace.root / "output/live"
        if not folder.is_dir() or folder.resolve() != folder:
            return None
        route = {
            "segment": "compose_layers.segment",
            "frames": "review_edit.frames",
            "compare": "review_edit.compare",
        }.get(action, action)
        reference = {
            "review_edit.compare": "baseline",
            "review_edit.listen": "path",
            "review_edit.measure": "path",
            "prepare_audio.compare": "path",
            "prepare_audio.separate": "path",
            "design_sound.compare": "base",
        }.get(route, "video")
        source = result["preview"] if route == "review_edit.cut" else options[reference]
        match = target(workspace, folder, source)
        if not match:
            return None
        path, key = match
        point = None
        if route in {
            "compose_layers.segment",
            "compose_layers.audition",
            "compose_layers.key",
            "compose_layers.adjust",
            "compose_layers.add",
        }:
            import av

            with av.open(str(path)) as video:
                stream = video.streams.video[0]
                frame = options.get("seed_frame", options.get("cut_frame"))
                if frame is None:
                    frame = options["start_frame"]
                at = frame / float(stream.average_rate)
                if route == "compose_layers.segment" and options.get("box"):
                    x, y, right, bottom = options["box"]
                    point = [(x + right) / (2 * stream.width), (y + bottom) / (2 * stream.height)]
            note = f"Frame {frame} on the published video."
        elif route == "review_edit.cut":
            at = result["marks"][-1]["time"]
            note = f"Final review sampled {len(result['marks'])} marks."
        elif route == "review_edit.compare":
            at = result["sampled_times"][-1]
            note = f"{options['focus']} - {options['intent']}"
        elif route == "review_edit.frames":
            if not any(item.type == "image" and item.data for item in result):
                return None
            times = json.loads(result[0].text)["sampled_times"]
            at = times[-1]
            note = "Sampled times (s): " + ", ".join(f"{t:.3f}" for t in times)
        elif route == "compose_layers.color":
            at = options["timestamps"][-1]
            note = f"Color analysis requested at {at:.3f}s."
        elif route in {
            "review_edit.listen",
            "review_edit.measure",
            "inspect_scene.view",
            "prepare_audio.compare",
            "prepare_audio.separate",
            "explore_motion.inspect",
            "explore_motion.compare",
            "compose_layers.grade",
            "design_sound.compare",
        }:
            at = options["start"]
            note = f"Range {at:.3f} to {options['end']:.3f} seconds."
        else:
            return None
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
