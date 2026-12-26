"""Look at decoded video: contact sheets, repeated pictures and motion against events."""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any


def sample_review(stats: list[dict], times: list[float], *, adjacent: bool = False) -> dict:
    """Return review leads for chronological samples on the inspected file's clock."""
    if not stats or len(stats) != len(times) or any(a >= b for a, b in zip(times, times[1:])):
        return {}
    leads: dict[str, Any] = {}
    changes = [row["change_from_previous_sample_255"] for row in stats[1:]]
    if adjacent and changes and max(changes) > 45:
        i = changes.index(max(changes))
        leads["change"] = dict(
            seconds=times[i:i + 2],
            review="Check intervening frames for a cut or flash. Never interpolate across a cut.",
        )
    elif adjacent and any(a < 1 and b >= 2 and c < 1 for a, b, c in zip(changes, changes[1:], changes[2:])):
        leads["cadence"] = (
            "Near-still steps alternate with movement. Check shot_cues on the source. "
            "For continuous action compare rife in try_cut retiming or render_time_map. Keep deliberate holds."
        )
    # Thumbnail brightness is a review cue, not a clipping or exposure diagnosis.
    levels = [row["mean_luma_255"] for row in stats]
    dark, bright = min(levels), max(levels)
    shadows = [row.get("fraction_below_32", 0) for row in stats]
    if dark < 48 or bright > 207 or max(shadows) > 0.25:
        i = levels.index(dark if dark < 255 - bright else bright)
        if max(shadows) > 0.25:
            i = shadows.index(max(shadows))
        leads["tone"] = dict(
            seconds=times[i], mean_luma_255=levels[i],
            review="Check detail with analyze_color and the image. Preserve intentional lighting. "
                   "Compare grade.curves in add_adjustment only if detail is lost.",
        )
    return {"picture_review": leads} if leads else {}


def clip_review(clip: dict, index: int, voiced: bool) -> dict:
    """Point from the clip under review to applicable, optional picture edits."""
    result: dict[str, Any] = {
        "focus": "Can you follow the intended subject? For a distracting background, compare a grade "
                 "on add_adjustment with an inverted segment_mask on the rendered shot. "
                 "For a whole-shot mismatch use analyze_color first and skip tracking.",
    }
    if voiced:
        result["timing"] = "Preserve visible speech sync. Check any offscreen voice against the picture."
    elif clip.get("time_map") and clip.get("interpolation", "off") != "off":
        result["timing"] = "Check apply_cut mapped_decisions and motion_review, then inspect moving edges."
    else:
        result["timing"] = (
            "If the action is rushed, check shot_cues and trim boundaries first. "
            "For smooth movement within a shot compare try_cut retiming on the same action. "
            "Keep other timing entries and verify the event."
        )
        if clip.get("speed", 1) < 1 and not clip.get("time_map"):
            result["constant_speed_option"] = dict(clip=index, speed=clip["speed"], interpolation="rife")
    return result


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


REVIEW_FRAMES = 16
OVERVIEW_FRAMES = 96
# AnyIO copies the request context into the sampling worker.
review_decoder_threads = ContextVar("review_decoder_threads", default=0)


def inspect_frames(video: Path, timestamps: list[float]) -> dict:
    """Return labelled frame sheets at requested video-relative seconds.

    More than 16 times make one overview of small frames with their times and brightness left out.

    Returns:
        Times, nominal frame indices, visual measurements and JPEG sheets in request order. Each visual row
        gives mean luma and change from the previous sample (0–255), plus nominal sample time minus requested
        time in milliseconds.
    """
    from clipflow.source.scenes.cards import create_timed_frame_sheets
    from clipflow.source.scenes.motion_analysis import read_video_timing

    if not 1 <= len(timestamps) <= OVERVIEW_FRAMES:
        raise ValueError(f"Expected 1 to {OVERVIEW_FRAMES} timestamps")

    timing = read_video_timing(str(video))
    if any(not math.isfinite(t) or not 0 <= t < timing.duration for t in timestamps):
        raise ValueError("Timestamp outside video duration")

    frame_count = round(timing.duration * timing.fps)
    frames = [min(round(t * timing.fps), frame_count - 1) for t in timestamps]
    times = [frame / timing.fps for frame in frames]
    if len(timestamps) > REVIEW_FRAMES:
        # The agent wrote its own script for this view of 90 frames.
        sheets = create_timed_frame_sheets(
            str(video), times, column_width=208, columns=6, per_sheet=OVERVIEW_FRAMES, header_height=20,
            decoder_threads=review_decoder_threads.get(), labels=[f"{time:.2f}" for time in times],
        )
        return {"overview": len(times), "note": "Small frames to choose moments. They do not count as review.",
                "sheets": sheets}
    stats: list[dict] = []
    sheets = create_timed_frame_sheets(
        str(video),
        times,
        sample_stats=stats,
        decoder_threads=review_decoder_threads.get(),
        column_width=640,
        columns=2,
        per_sheet=4,
        labels=[f"#{frame}  {time:.4f} s" for frame, time in zip(frames, times)],
    )
    for row, actual, requested in zip(stats, times, timestamps):
        row["sample_offset_ms"] = round((actual - requested) * 1000, 3)
    return {
        "fps": timing.fps,
        "requested_times": timestamps,
        "frame_indices": frames,
        "sampled_times": times,
        "visual": stats,
        **sample_review(stats, times, adjacent=all(b == a + 1 for a, b in zip(frames, frames[1:]))),
        "sheets": sheets,
    }
