"""Check rendered motion against events."""

from contextlib import contextmanager
from typing import Any


@contextmanager
def motion_review(plan, fps: int = 30, *, targets=None):
    """Collect diagnostics only for renders that use time maps."""
    if not any(getattr(c, "time_map", None) is not None for c in plan.clips):
        yield {}
        return
    from clipflow.picture.rendering.enhance.interpolation import interpolation_report

    rows: dict[int, dict] = {}
    report: dict[str, Any] = {}
    for i, event in (targets or {}).items():
        if plan.clips[i].time_map is not None:
            rows[i] = dict(target=event)
    with interpolation_report(rows) as counts:
        yield report
    report["mapped_decisions"] = dict(counts)
    clips = []
    for i, row in rows.items():
        clip = plan.clips[i]
        notes = []
        if "target" in row:
            event = row.pop("target")
            frame = row.pop("closest_frame", None)
            if frame is not None:
                delta = (frame / fps + plan.music_start - event["target_beat"]) * 1000
                row["event"] = dict(preview_frame=frame, target_beat=event["target_beat"],
                                    offset_ms=round(delta, 3), source_error_ms=round(row.pop("distance") * 1000, 3))
                if abs(delta) > 1000 / fps + 1e-6:
                    notes.append("Nearest emitted source timestamp misses the beat by over one frame. Review the trim.")
        if row["frames"] and row["duplicates"] * 2 >= row["frames"]:
            if getattr(clip, "interpolation", None) == "off":
                notes.append("Repeated timestamps. For continuous motion within one shot, compare interpolation "
                             "'rife' on the same time map. Keep intentional holds.")
            else:
                notes.append("Check for stutter. Try a faster curve or a more active source interval.")
        elif row["decisions"]["repeat"] * 2 > row["frames"]:
            notes.append("Many source pairs look alike. Check motion before slowing further.")
        if row["issues"]["local_warp"]:
            notes.append("Local edge distortion suspected. Frames with this warning were retained.")
        if row["issues"]:
            notes.append("Inspect flagged frames. Try off or shorten the ramp if edges double or bend.")
        if row["decisions"]["missing_weights"]:
            notes.append("No local interpolation weights. Original frames held.")
        if row["decisions"]["missing_dependency"]:
            notes.append("Install clipflow[interpolation] for local inference. Original frames held.")
        for sample in row["samples"]:
            sample["preview_seconds"] = round(sample["frame"] / fps, 6)
        clips.append(dict(clip=i, **row, notes=notes,
                          grid_offset_ms=round((row["first"] / fps + plan.music_start - clip.timeline_start) * 1000, 3)))
    report["motion_review"] = clips
