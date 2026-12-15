"""Choose review questions from existing frame samples without changing the edit."""


def sample_review(stats: list[dict], times: list[float], *, adjacent: bool = False) -> dict:
    """Return review leads for chronological samples on the inspected file's clock."""
    if not stats or len(stats) != len(times) or any(a >= b for a, b in zip(times, times[1:])):
        return {}
    leads = {}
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
    result = {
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
