"""Give measurements instead of sound to clients whose model cannot hear."""

import base64
import io
import json
import sqlite3
from statistics import median

HEARING = (
    "You cannot hear audio. Plan and build sound, then measure every mix. Use sync with 5+ frames to catch a "
    "picture change. Sound estimates use 20 ms steps. Positive from_picture_ms means sound changed later. Check beats with "
    "inspect_music and words with inspect_scene.lines. Report measured, not heard in critique and delivery. "
    "Ask the user to listen when choosing close takes or balances."
)
ADVICE = {
    "inspect_scene.lines": "Check both word edges against frames. Segment times alone cannot establish lip sync.",
    "prepare_audio.compare": "Compare pauses, levels and tails. Keep the original on a tie. BandIt supplies speech "
                             "and effects, Demucs only vocals. Trim relative to stem_origin and check sync.",
    "mix_audio.from_cut": "Place dialogue without doubling ambience. After rendering use measure with reference "
                          "and marks on lines and hits. Check sync around changed events.",
    "review_edit.frames": "Check action before moving sound. A picture change may be a cut. Levels cannot prove "
                          "clarity. For visual revisions compare the weakest passage with the baseline. Stop on a tie.",
}
WAITING = "A call over two minutes may move to the background. Do independent work or wait for its notice, never poll."
UNHEARD = "measured, not heard"


def hears(session) -> bool:
    """Tell whether the connected client passes sound to its model. Unknown clients keep the sound."""
    info = getattr(getattr(session, "client_params", None), "clientInfo", None)
    return not str(getattr(info, "name", "")).lower().startswith("claude")


def sync_context(workspace, video, start, end, times):
    """Keep overview samples and bracket a prominent change when the frame budget allows."""
    from clipflow.sound.sfx.sound_cues import shot_cues
    from clipflow.source.catalog.catalog_cache import cached_fingerprint
    from clipflow.source.dialogue.transcript_store import segment_preview

    context = {}
    try:
        source = cached_fingerprint(workspace.video(video, allow_generated=True))
        if source and (lines := segment_preview(workspace.catalog(), source, start, end)):
            context["transcript_segments"] = lines
    except (OSError, ValueError, sqlite3.Error):
        pass  # A missing or busy catalog must not prevent file review.
    if len(times) < 5:
        return times, context
    import cv2

    try:
        rows = shot_cues(workspace, video, start, end, adaptive=True, max_width=128)["frames"]
    except (OSError, RuntimeError, ValueError, cv2.error):
        return times, context
    if len(rows) < len(times):
        return times, context
    peak = max(range(len(rows)), key=lambda i: rows[i]["mae"])
    change = rows[peak]
    if peak == len(rows) - 1 or change["mae"] < max(8, 2 * median(row["mae"] for row in rows)):
        return times, context
    at = change["at"]
    nearby = [max(start, at - change["step_s"]), at, rows[peak + 1]["at"]]
    # Replace the three closest samples, leaving the rest of the window covered.
    keep = sorted(times, key=lambda t: abs(t - at))[3:]
    return sorted(keep + nearby), dict(context, picture_change_s=at)


def _measured(part, context):
    """Describe one WAV with the measurements of `review_edit.measure`, on the file clock when it is known."""
    import soundfile as sf
    from mcp.types import TextContent

    from clipflow.sound.mix.mix_measure import levels, quiet_intervals
    from clipflow.sound.sfx.sound_cues import review_changes

    pcm, rate = sf.read(io.BytesIO(base64.b64decode(part.data)), always_2d=True, dtype="float32")
    meta = part.meta or {}
    first = round(float(meta.get("clipflow/start", 0)) * rate)
    report = dict(sound=UNHEARD, clock="file" if "clipflow/start" in meta else "excerpt",
                  seconds=[first / rate, (first + len(pcm)) / rate], **context)
    if len(pcm):
        window = levels(pcm, first)
        report.update({key: window[key] for key in ("peak_dbfs", "rms_dbfs", "peak_s")},
                      quiet_intervals_s=quiet_intervals(pcm, first, -70.0)[:100])
        changes = review_changes(pcm, first / rate)
        if changes:
            if "picture_change_s" in context:
                for row in changes:
                    row["from_picture_ms"] = round(1000 * (row["at_s"] - context["picture_change_s"]))
            report["sound_changes"] = changes
    return TextContent(type="text", text=json.dumps(report, ensure_ascii=False, separators=(",", ":")))


def measure_sound(result, context=None):
    """Replace every sound of a reply with its measurements. Other parts keep their order."""
    parts = result[0] if isinstance(result, tuple) else result
    if not isinstance(parts, list) or not any(getattr(part, "type", None) == "audio" for part in parts):
        return result
    parts = [_measured(part, context or {}) if getattr(part, "type", None) == "audio" else part for part in parts]
    return (parts, *result[1:]) if isinstance(result, tuple) else parts
