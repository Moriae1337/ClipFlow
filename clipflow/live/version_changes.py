"""List what changed between two published Live versions.

A plan is copied beside each published snapshot, so later edits to the project cannot rewrite history.
Changes are facts computed by ClipFlow, independent of what an agent says it did. Times are output
seconds on the newer version; a removal is placed where it was in the older version. Without a saved
plan both videos are compared as small grey thumbnails: that shows where the picture differs, not what
or why, and ignores sound.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from clipflow.core.files import write_json_atomic
from clipflow.live.activity import revision_key

if TYPE_CHECKING:
    import numpy as np

SIZE = (64, 36)  # Thumbnail width and height: small enough to ignore compression noise and scaling.
RATE = 12.0  # Samples per second.
PIXEL = 18  # A thumbnail pixel whose grey level moved more than this (of 255) counts as changed.
SHARE = 0.03  # A moment differs when more than this share of its pixels changed.
GAP = 0.25  # Seconds of sameness that still join two differing spans into one.
VERSION = 1  # Bump when the comparison changes, so cached results are recomputed.


def thumbnails(video: Path) -> tuple[np.ndarray, np.ndarray]:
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
        found.append(dict(start=round(span["start"], 3), end=round(span["end"], 3), area="picture",
                          action=action, text=text))
    if len(old_times) and old_times[-1] > new_times[-1] + step:
        at = float(new_times[-1] + step)
        found.append(dict(start=round(at, 3), end=round(at, 3), area="picture", action="removed",
                          text=f"shorter: the previous version ran {old_times[-1] + step - at:.2f}s longer"))
    return found


def picture_changes(old: Path, new: Path) -> Optional[list[dict]]:
    """Cached picture comparison of two snapshot files in the same folder, or None if they cannot be read."""
    try:
        cache = new.parent / f".diff-{revision_key(old)[:16]}-{revision_key(new)[:16]}.json"
        if cache.is_file() and not cache.is_symlink():
            data = json.loads(cache.read_text(encoding="utf8"))
            if data.get("version") == VERSION:
                return data["changes"]
        found = differing(thumbnails(old), thumbnails(new))
        write_json_atomic(cache, dict(version=VERSION, changes=found))
        return found
    except (OSError, ValueError, LookupError):
        return None
    except Exception as error:
        if type(error).__module__.startswith("av"):
            return None
        raise


_LIMIT = 16_777_216
_EPS = 1e-3


def project_for(video: Path) -> Optional[dict]:
    """Return the project plan rendered as the whole of `video`, or None when it cannot be matched."""
    plan, report = video.with_name("project.json"), video.with_name("report.json")
    try:
        if not plan.is_file() or not report.is_file():
            return None
        if any(p.is_symlink() or p.stat().st_size > _LIMIT for p in (plan, report)):
            return None
        meta = json.loads(report.read_text(encoding="utf8"))
        if meta.get("start") or meta.get("end") != meta.get("total") or Path(meta["output"]).name != video.name:
            return None
        data = json.loads(plan.read_text(encoding="utf8"))
        return data if isinstance(data, dict) and isinstance(data.get("edit"), dict) else None
    except (OSError, ValueError, LookupError, TypeError):
        return None


def save_plan(source: Path, snapshot: Path) -> None:
    """Keep the project plan of `source` beside its published `snapshot`, when there is one."""
    data = project_for(source)
    if data is not None:
        write_json_atomic(snapshot.parent / f".plan-{revision_key(snapshot)}.json", data)


def read_plan(snapshot: Path) -> Optional[dict]:
    """Read the plan saved for this exact snapshot file."""
    path = snapshot.parent / f".plan-{revision_key(snapshot)}.json"
    try:
        if path.is_file() and not path.is_symlink() and path.stat().st_size <= _LIMIT:
            data = json.loads(path.read_text(encoding="utf8"))
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        pass
    return None


def _kinds(value: Any) -> list[str]:
    """Collect every `kind` named inside a nested effect description, in order."""
    found = []
    if isinstance(value, dict):
        if isinstance(value.get("kind"), str):
            found.append(value["kind"])
        for item in value.values():
            found += _kinds(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found += _kinds(item)
    return found


def _difference(old: list[str], new: list[str]) -> str:
    added = list(new)
    removed = []
    for kind in old:
        if kind in added:
            added.remove(kind)
        else:
            removed.append(kind)
    parts = [f"added {', '.join(added)}" if added else "", f"removed {', '.join(removed)}" if removed else ""]
    return "; ".join(p for p in parts if p) or "settings changed"


def _name(path: str) -> str:
    return Path(str(path)).name


_GRADE_NEUTRAL = dict(contrast=1, brightness=0, saturation=1, gamma=1)


def _grade(adjustment: dict) -> str:
    values = [f"{k} {adjustment[k]:g}" for k, neutral in _GRADE_NEUTRAL.items()
              if k in adjustment and adjustment[k] != neutral]
    return ", ".join(values) or "neutral"


def _layer_content(layer: dict) -> str:
    """Name what a layer shows: its effects for an adjustment layer, else its source."""
    kinds = list(dict.fromkeys(_kinds({k: v for k, v in layer.items() if k != "children"})))
    if layer.get("adjustment") or str(layer.get("source_id", "")).startswith("@"):
        return ", ".join(kinds) or "adjustment"
    return ", ".join([_name(layer.get("source_id", ""))] + kinds)


def _change(start: float, end: float, area: str, action: str, text: str) -> dict:
    return dict(start=round(max(0.0, start), 3), end=round(max(start, end), 3), area=area, action=action, text=text)


def _close(a, b) -> bool:
    return abs(float(a) - float(b)) <= _EPS


def _source_text(clip: dict) -> str:
    return f"{_name(clip['asset_path'])} {clip['source_start']:.2f}s"


def _closest_clip(clip: dict, before: list, unused: set) -> Optional[int]:
    """Return the unused earlier clip that shares the most source time, if any."""
    best, overlap = None, 0.0
    for i in unused:
        other = before[i]
        if other["asset_path"] != clip["asset_path"]:
            continue
        shared = min(other["source_end"], clip["source_end"]) - max(other["source_start"], clip["source_start"])
        if shared > overlap:
            best, overlap = i, shared
    return best


def _clip_changes(other: dict, clip: dict, zero_old: float, start: float, end: float) -> list[dict]:
    """Describe how one clip differs from its earlier form, at its new `start` and `end`."""
    found = []
    if not (_close(other["source_start"], clip["source_start"]) and _close(other["source_end"], clip["source_end"])):
        found.append(_change(start, end, "shot", "trimmed",
                             f"source {other['source_start']:.2f}-{other['source_end']:.2f}s "
                             f"-> {clip['source_start']:.2f}-{clip['source_end']:.2f}s"))
    elif not (_close(other["timeline_start"] - zero_old, start) and _close(other["timeline_end"] - zero_old, end)):
        found.append(_change(start, end, "shot", "moved",
                             f"moved from {other['timeline_start'] - zero_old:.2f}s"))
    if not _close(other.get("speed", 1), clip.get("speed", 1)) or other.get("time_map") != clip.get("time_map"):
        text = ("speed ramp" if clip.get("time_map")
                else f"speed {other.get('speed', 1):g}x -> {clip.get('speed', 1):g}x")
        found.append(_change(start, end, "speed", "changed", text))
    if other.get("interpolation", "off") != clip.get("interpolation", "off"):
        found.append(_change(start, end, "speed", "changed", f"interpolation {clip.get('interpolation', 'off')}"))
    if other.get("framing") != clip.get("framing"):
        found.append(_change(start, end, "effect", "changed", "framing"))
    if other.get("effect_stack") != clip.get("effect_stack"):
        found.append(_change(start, end, "effect", "changed",
                             "effects " + _difference(_kinds(other.get("effect_stack")),
                                                      _kinds(clip.get("effect_stack")))))
    return found


def _clips(old: dict, new: dict) -> list[dict]:
    """Match each clip to the earlier clip of the same source moment, then describe what differs."""
    zero_old, zero_new = old.get("music_start", 0.0), new.get("music_start", 0.0)
    before = list(old.get("clips") or [])
    unused = set(range(len(before)))
    found = []
    for clip in sorted(new.get("clips") or [], key=lambda c: c["timeline_start"]):
        start, end = clip["timeline_start"] - zero_new, clip["timeline_end"] - zero_new
        same = next((i for i in unused if clip == before[i]), None) if _close(zero_old, zero_new) else None
        if same is not None:
            unused.discard(same)
            continue
        best = _closest_clip(clip, before, unused)
        if best is not None:
            unused.discard(best)
            found += _clip_changes(before[best], clip, zero_old, start, end)
        elif any(c["timeline_start"] - zero_old < end - _EPS and c["timeline_end"] - zero_old > start + _EPS
                 for c in before):
            found.append(_change(start, end, "shot", "replaced", f"shot replaced with {_source_text(clip)}"))
        else:
            found.append(_change(start, end, "shot", "added", f"shot added: {_source_text(clip)}"))
    replaced = [c for c in found if c["action"] == "replaced"]
    for i in sorted(unused, key=lambda i: before[i]["timeline_start"]):
        clip = before[i]
        start, end = clip["timeline_start"] - zero_old, clip["timeline_end"] - zero_old
        source = _source_text(clip)
        # A removed shot under a replacement is the same change, said once as "old -> new".
        cover = next((c for c in replaced if c["start"] - _EPS <= start and end <= c["end"] + _EPS), None)
        if cover is not None:
            cover["text"] = cover["text"].replace("shot replaced with ", f"shot {source} -> ", 1)
        else:
            found.append(_change(start, end, "shot", "removed", f"shot removed: {source}"))
    return found


def _cut_times(edit: dict) -> dict[int, float]:
    clips = edit.get("clips") or []
    return {i: clip["timeline_end"] - edit.get("music_start", 0.0) for i, clip in enumerate(clips)}


def _transitions(old: dict, new: dict, fps: float) -> list[dict]:
    """Match transitions by the cut time they sit on; clip indices shift when shots are added."""
    def by_time(edit):
        cuts = _cut_times(edit)
        return {round(cuts[t["after_clip"]] * fps): {k: v for k, v in t.items() if k != "after_clip"}
                for t in edit.get("transitions") or [] if t["after_clip"] in cuts}

    before, after = by_time(old), by_time(new)
    found = []
    for frame in sorted(set(before) | set(after)):
        a, b = before.get(frame), after.get(frame)
        if a == b:
            continue
        item = b or a
        half = item.get("duration_frames", 1) / fps / 2
        at = frame / fps
        kinds = _kinds(item) or [item.get("mode", "cut")]
        if a is None:
            found.append(_change(at - half, at + half, "transition", "added", "transition " + ", ".join(kinds)))
        elif b is None:
            found.append(_change(at - half, at + half, "transition", "removed", "transition removed"))
        else:
            found.append(_change(at - half, at + half, "transition", "changed",
                                 "transition " + _difference(_kinds(a), _kinds(b))))
    return found


def _framed(old: list, new: list, fps: float, area: str, key, span, describe) -> list[dict]:
    """Compare items placed on output frames, matched by `key`; `span` gives (first, stop) frames."""
    before = {key(item): item for item in old}
    after = {key(item): item for item in new}
    found = []
    for name in list(after) + [k for k in before if k not in after]:
        a, b = before.get(name), after.get(name)
        if a == b:
            continue
        first, stop = span(b or a)
        action = "added" if a is None else "removed" if b is None else "changed"
        found.append(_change(first / fps, stop / fps, area, action, describe(b or a, action)))
    return found


def changes(old: dict, new: dict) -> list[dict]:
    """List visible and audible differences from plan `old` to plan `new`, ordered by time.

    Returns:
        Items with `start` and `end` in output seconds, `area` (shot, speed, effect, transition,
        grade, layer, voice, sound, look) and `action` (added, removed, changed, replaced, trimmed, moved).
    """
    fps = float(new.get("fps") or 24)
    edit_old, edit_new = old.get("edit") or {}, new.get("edit") or {}
    length = edit_new.get("music_end", 0.0) - edit_new.get("music_start", 0.0)
    found = _clips(edit_old, edit_new) + _transitions(edit_old, edit_new, fps)

    found += _framed(old.get("adjustments") or [], new.get("adjustments") or [], fps, "grade",
                     lambda a: (a.get("start", 0), a.get("end")),
                     lambda a: (a.get("start", 0), a.get("end") or round(length * fps)),
                     lambda a, action: f"grade {action}: {_grade(a)}")
    found += _framed(list(old.get("layers") or []), list(new.get("layers") or []), fps, "layer",
                     lambda layer: layer["id"],
                     lambda layer: (layer.get("start_frame", 0), layer.get("start_frame", 0) + layer["duration_frames"]),
                     lambda layer, action: f"layer {layer['id']} ({_layer_content(layer)}) {action}")
    found += _framed(list(edit_old.get("dialogue_overlays") or []), list(edit_new.get("dialogue_overlays") or []), 1.0, "voice",
                     lambda v: (v["asset_path"], round(v["source_start"], 3), round(v["timeline_start"], 3)),
                     lambda v: (v["timeline_start"] - edit_new.get("music_start", 0.0),
                                v["timeline_start"] - edit_new.get("music_start", 0.0)
                                + v["source_end"] - v["source_start"]),
                     lambda v, action: f"voice line {action}")
    whole = [("animation", "effect", "animation effects"), ("lut", "look", "LUT"), ("audio", "sound", "audio mix")]
    for field, area, label in whole:
        if old.get(field) != new.get(field):
            text = f"{label} {_difference(_kinds(old.get(field)), _kinds(new.get(field)))}" if field == "animation" \
                else f"{label} changed"
            found.append(_change(0.0, length, area, "changed", text))
    music = ("music_path", "music_start", "music_end")
    if any(edit_old.get(k) != edit_new.get(k) for k in music):
        found.append(_change(0.0, length, "sound", "changed", "music window changed"))
    if any(old.get(k) != new.get(k) for k in ("width", "height", "fps")):
        found.append(_change(0.0, length, "look", "changed", "frame size or rate changed"))
    return sorted(found, key=lambda c: (c["start"], c["end"], c["area"]))


def changes_between(files: list[Path], index: int) -> dict:
    """What changed from `files[index - 1]` to `files[index]`, by plan when both have one, else by picture.

    Returns:
        `method` ("plan", "pictures" or None when nothing could be compared) and `changes`. A picture
        comparison decodes both videos, so call it off the UI thread.
    """
    rows = version_changes(files, index)
    if rows is not None:
        return dict(method="plan", changes=rows)
    if 0 < index < len(files):

        rows = picture_changes(files[index - 1], files[index])
        if rows is not None:
            return dict(method="pictures", changes=rows)
    return dict(method=None, changes=None)


def version_changes(files: list[Path], index: int) -> Optional[list[dict]]:
    """Changes from the version before `files[index]`; None when either lacks a saved plan."""
    if index <= 0 or index >= len(files):
        return None
    old, new = read_plan(files[index - 1]), read_plan(files[index])
    if old is None or new is None:
        return None
    try:
        return changes(old, new)
    except (LookupError, TypeError, ValueError, ArithmeticError):
        return None  # A plan from another schema version must not break playback.
