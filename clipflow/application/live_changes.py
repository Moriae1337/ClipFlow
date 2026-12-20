"""List what changed between two published Live versions from their ClipFlow project plans.

A plan is copied beside each published snapshot, so later edits to the project cannot rewrite history.
Changes are facts computed by ClipFlow, independent of what an agent says it did. Times are output
seconds on the newer version; a removal is placed where it was in the older version.
"""

import json
from pathlib import Path
from typing import Any, Optional

from clipflow.application.live_activity import revision_key
from clipflow.infrastructure.json_io import write_json_atomic

_LIMIT = 16_777_216
_EPS = 1e-3


def project_for(video: Path) -> Optional[dict]:
    """Return the project plan rendered as the whole of ``video``, or None when it cannot be matched."""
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
    """Keep the project plan of ``source`` beside its published ``snapshot``, when there is one."""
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
    """Collect every ``kind`` named inside a nested effect description, in order."""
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


def _clips(old: dict, new: dict) -> list[dict]:
    """Match each clip to the earlier clip of the same source moment, then describe what differs."""
    zero_old, zero_new = old.get("music_start", 0.0), new.get("music_start", 0.0)
    before = list(old.get("clips") or [])
    unused = set(range(len(before)))
    found = []
    for clip in sorted(new.get("clips") or [], key=lambda c: c["timeline_start"]):
        start, end = clip["timeline_start"] - zero_new, clip["timeline_end"] - zero_new
        if any(clip == before[i] and _close(zero_old, zero_new) for i in unused):
            unused.discard(next(i for i in unused if clip == before[i]))
            continue
        best, overlap = None, 0.0
        for i in unused:
            other = before[i]
            if other["asset_path"] != clip["asset_path"]:
                continue
            shared = min(other["source_end"], clip["source_end"]) - max(other["source_start"], clip["source_start"])
            if shared > overlap:
                best, overlap = i, shared
        if best is None:
            covered = [c for c in before if c["timeline_start"] - zero_old < end - _EPS
                       and c["timeline_end"] - zero_old > start + _EPS]
            source = f"{_name(clip['asset_path'])} {clip['source_start']:.2f}s"
            if covered:
                found.append(_change(start, end, "shot", "replaced", f"shot replaced with {source}"))
            else:
                found.append(_change(start, end, "shot", "added", f"shot added: {source}"))
            continue
        unused.discard(best)
        other = before[best]
        if not (_close(other["source_start"], clip["source_start"]) and _close(other["source_end"], clip["source_end"])):
            found.append(_change(start, end, "shot", "trimmed",
                                 f"source {other['source_start']:.2f}-{other['source_end']:.2f}s "
                                 f"-> {clip['source_start']:.2f}-{clip['source_end']:.2f}s"))
        elif not (_close(other["timeline_start"] - zero_old, start) and _close(other["timeline_end"] - zero_old, end)):
            found.append(_change(start, end, "shot", "moved",
                                 f"moved from {other['timeline_start'] - zero_old:.2f}s"))
        if not _close(other.get("speed", 1), clip.get("speed", 1)) or other.get("time_map") != clip.get("time_map"):
            if clip.get("time_map"):
                found.append(_change(start, end, "speed", "changed", "speed ramp"))
            else:
                found.append(_change(start, end, "speed", "changed",
                                     f"speed {other.get('speed', 1):g}x -> {clip.get('speed', 1):g}x"))
        if other.get("interpolation", "off") != clip.get("interpolation", "off"):
            found.append(_change(start, end, "speed", "changed", f"interpolation {clip.get('interpolation', 'off')}"))
        if other.get("effect_stack") != clip.get("effect_stack"):
            found.append(_change(start, end, "effect", "changed",
                                 "effects " + _difference(_kinds(other.get("effect_stack")),
                                                          _kinds(clip.get("effect_stack")))))
    replaced = [c for c in found if c["action"] == "replaced"]
    for i in sorted(unused, key=lambda i: before[i]["timeline_start"]):
        clip = before[i]
        start, end = clip["timeline_start"] - zero_old, clip["timeline_end"] - zero_old
        source = f"{_name(clip['asset_path'])} {clip['source_start']:.2f}s"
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
    """Compare items placed on output frames, matched by ``key``; ``span`` gives (first, stop) frames."""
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
    """List visible and audible differences from plan ``old`` to plan ``new``, ordered by time.

    :returns: Items with ``start`` and ``end`` in output seconds, ``area`` (shot, speed, effect, transition,
        title, grade, layer, voice, sound, look) and ``action`` (added, removed, changed, replaced, trimmed, moved).
    """
    fps = float(new.get("fps") or 24)
    edit_old, edit_new = old.get("edit") or {}, new.get("edit") or {}
    length = edit_new.get("music_end", 0.0) - edit_new.get("music_start", 0.0)
    found = _clips(edit_old, edit_new) + _transitions(edit_old, edit_new, fps)

    titles = lambda plan: list((plan.get("typography") or {}).get("titles") or [])  # noqa: E731
    found += _framed(titles(old), titles(new), fps, "title", lambda t: t["text"],
                     lambda t: (t["start"], t["end"]), lambda t, action: f"title \"{t['text']}\" {action}")
    found += _framed(old.get("adjustments") or [], new.get("adjustments") or [], fps, "grade",
                     lambda a: (a.get("start", 0), a.get("end")),
                     lambda a: (a.get("start", 0), a.get("end") or round(length * fps)),
                     lambda a, action: f"grade {action}: {_grade(a)}")
    found += _framed(list(old.get("layers") or []), list(new.get("layers") or []), fps, "layer",
                     lambda layer: layer["id"],
                     lambda layer: (layer.get("start_frame", 0), layer.get("start_frame", 0) + layer["duration_frames"]),
                     lambda layer, action: f"layer {layer['id']} ({_layer_content(layer)}) {action}")
    voice = lambda edit: list(edit.get("dialogue_overlays") or [])  # noqa: E731
    found += _framed(voice(edit_old), voice(edit_new), 1.0, "voice",
                     lambda v: (v["asset_path"], round(v["source_start"], 3), round(v["timeline_start"], 3)),
                     lambda v: (v["timeline_start"] - edit_new.get("music_start", 0.0),
                                v["timeline_start"] - edit_new.get("music_start", 0.0)
                                + v["source_end"] - v["source_start"]),
                     lambda v, action: f"voice line {action}")
    whole = [("animation", "effect", "animation effects"), ("lut", "look", "LUT"), ("subtitles", "title", "subtitles"),
             ("audio", "sound", "audio mix")]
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
    """What changed from ``files[index - 1]`` to ``files[index]``, by plan when both have one, else by picture.

    :returns: ``method`` ("plan", "pictures" or None when nothing could be compared) and ``changes``.
        A picture comparison decodes both videos, so call it off the UI thread.
    """
    rows = version_changes(files, index)
    if rows is not None:
        return dict(method="plan", changes=rows)
    if 0 < index < len(files):
        from clipflow.application.live_diff import picture_changes

        rows = picture_changes(files[index - 1], files[index])
        if rows is not None:
            return dict(method="pictures", changes=rows)
    return dict(method=None, changes=None)


def version_changes(files: list[Path], index: int) -> Optional[list[dict]]:
    """Changes from the version before ``files[index]``; None when either lacks a saved plan."""
    if index <= 0 or index >= len(files):
        return None
    old, new = read_plan(files[index - 1]), read_plan(files[index])
    if old is None or new is None:
        return None
    try:
        return changes(old, new)
    except (LookupError, TypeError, ValueError, ArithmeticError):
        return None  # A plan from another schema version must not break playback.
