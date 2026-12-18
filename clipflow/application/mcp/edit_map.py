"""Summarize authored edit boundaries and review samples on a render's own clock."""

import json
from bisect import bisect_left
from pathlib import Path

from clipflow.contracts.plan import EditPlan
from clipflow.contracts.retiming import preview_frame
from clipflow.rendering.timeline import _timeline_video_parts

PAGE = 24


def _clock(path: Path) -> dict:
    """Read stream headers only. Unknown frame counts stay unknown."""
    import av

    with av.open(str(path)) as container:
        video = container.streams.video[0]
        fps = float(video.average_rate) if video.average_rate else None
        seconds = float(video.duration * video.time_base) if video.duration and video.time_base else None
        return dict(
            fps=fps,
            frames=video.frames or None,
            duration_s=seconds,
            audio_streams=len(container.streams.audio),
        )


def _plan(workspace, reference, clock):
    path = workspace.contained(workspace.root / reference)
    if path.suffix.lower() != ".json" or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Invalid edit snapshot")
    data = json.loads(path.read_bytes())
    edit = EditPlan.model_validate(data.get("edit", data))
    fps = data.get("fps") or round(clock["fps"])
    if not isinstance(fps, int) or abs(fps - clock["fps"]) > 0.001:
        raise ValueError("Incompatible frame rate")
    parts, total = _timeline_video_parts(edit, fps)
    if clock["frames"] and total != clock["frames"]:
        raise ValueError("Incompatible duration")
    cuts, cues = [], []
    cursor = 0
    for part in parts:
        if cursor:
            cuts.append(cursor)
        if part.input_index is None:
            cues.append([cursor, "gap"])
        else:
            clip = edit.clips[part.input_index]
            if clip.effect_stack:
                cues.extend([cursor, op.kind] for op in clip.effect_stack.effects)
        cursor += part.frame_count
    for transition, window in zip(edit.transitions, edit.transition_windows()):
        cues.append([window.cut, transition.mode])
    if data.get("audio"):
        for track in data["audio"]["tracks"]:
            if not track.get("muted"):
                for event in track["events"]:
                    cues.append([preview_frame(event["at"], 0, fps), track["role"]])
    else:
        for line in edit.dialogue_overlays:
            cues.append([preview_frame(line.timeline_start, edit.music_start, fps), "voice"])
    return dict(
        source="plan",
        cuts=cuts,
        plan=path.relative_to(workspace.root).as_posix(),
        music_start_s=edit.music_start,
        cues=sorted(cues),
    )


def describe(workspace, path, report=None):
    """Extract optional navigation hints without making review depend on a sidecar."""
    try:
        clock = _clock(path)
    except (OSError, ValueError, IndexError, ImportError, OverflowError):
        return {"source": "unavailable"}
    result = dict(clock, source="unknown")
    if not report:
        return result
    if report.get("plan"):
        try:
            result.update(_plan(workspace, report["plan"], clock))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, IndexError):
            result["source"] = "unmatched_plan"
    for layer in report.get("vfx_layers") or []:
        if isinstance(layer, dict) and isinstance(layer.get("start_frame"), int):
            for effect in layer.get("effects") or []:
                if isinstance(effect, str):
                    result.setdefault("cues", []).append([layer["start_frame"], effect])
    return result


def bind(state, workspace, path, digest, report=None, cut_frames=None):
    """Bind metadata to file content so a trial cannot overwrite the active map."""
    maps = state.setdefault("maps", {})
    info = maps.get(digest)
    if info is None or (report and info.get("source") in ("unknown", "unavailable")):
        info = describe(workspace, path, report)
    if cut_frames is not None:
        if cut_frames != sorted(set(cut_frames)) or any(
            frame <= 0 or (info.get("frames") and frame >= info["frames"]) for frame in cut_frames
        ):
            raise ValueError("cut_frames must be increasing interior frame numbers")
        info = dict(info, source="provided", cuts=cut_frames)
    maps[digest] = info


def page(state, offset=0):
    """Report sampled sides in [cut-3, cut) and [cut, cut+3), never artistic scores."""
    info = state.get("maps", {}).get(state["digest"], {"source": "unknown"})
    result = {key: value for key, value in info.items() if key not in ("cuts", "cues")}
    stops = info.get("cuts")
    cues = info.get("cues", [])
    samples = sorted(state.get("sampled_frames", state.get("last_frame_indices", [])))
    if samples and info.get("frames"):
        # Show one unexamined span even for external drafts with no known boundaries.
        edges = [-1, *samples, info["frames"]]
        start, end = max(zip(edges, edges[1:]), key=lambda pair: pair[1] - pair[0])
        if end > start + 1:
            result["largest_unsampled_frames"] = [start + 1, end]
    if stops is not None:
        cuts = stops[offset : offset + PAGE]
        missing = []
        for frame in cuts:
            pos = bisect_left(samples, frame)
            left = pos > 0 and samples[pos - 1] >= frame - 3
            right = pos < len(samples) and samples[pos] < frame + 3
            if not (left and right):
                missing.append(frame)
        result.update(cut_count=len(stops), cut_frames=cuts)
        if samples:
            result["missing_side_within_3f"] = missing
    if cues:
        result["scheduled_frame_cues"] = cues[offset : offset + PAGE]
    if offset + PAGE < max(len(stops or []), len(cues)):
        result["next_offset"] = offset + PAGE
    return result
