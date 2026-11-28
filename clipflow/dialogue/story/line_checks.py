"""Check each placed voice line against the cut picture, without a model."""

from typing import Optional

from clipflow.contracts.plan import EditPlan

# Pass marks; each line is judged against them, not folded into a single score.
MIN_VOICE_OVER_MUSIC_DB = 6.0
MAX_SYNC_OFFSET_SECONDS = 1 / 30
WORD_EDGE_SECONDS = 0.03


def words_near(transcript: dict, start: float, end: float) -> list:
    """Transcript words that overlap a source span."""
    return [w for s in transcript["segments"] for w in s.get("words") or [] if w["end"] > start and w["start"] < end]


def inside_word(time: float, words: list) -> bool:
    """Whether a source second falls inside a word rather than at its edge."""
    return any(w["start"] + WORD_EDGE_SECONDS < time < w["end"] - WORD_EDGE_SECONDS for w in words)


def synced_clips(plan: EditPlan, voice: dict) -> list:
    """Clips under a line that show its own footage: their source follows the voice's source."""
    shift = voice["source_start"] - voice["timeline_start"]
    return [c for c in plan.clips
            if c.timeline_end > voice["timeline_start"] and c.timeline_start < voice["timeline_end"]
            and abs((c.source_start - c.timeline_start) - shift) < 1.0]


def check_line(plan: EditPlan, voice: dict, transcript: dict, level: Optional[dict] = None) -> dict:
    """Measure one placed line; each pass is True, False, or None when the check does not apply.

    :param voice: Placed cue; ``timeline_*`` share the clips' clock, ``source_*`` the video's.
    :param level: ``dict(voice_db, music_db)`` after gain fitting, or ``None`` when unmeasured.
    """
    shift = voice["source_start"] - voice["timeline_start"]
    words = words_near(transcript, voice["source_start"], voice["source_end"])
    clipped = [w["word"] for w in words if w["start"] < voice["source_start"] - 1e-6
               or w["end"] > voice["source_end"] + 1e-6]
    cuts = [c.timeline_start for c in plan.clips if voice["timeline_start"] < c.timeline_start < voice["timeline_end"]]
    offset = max((round(abs((c.source_start - c.timeline_start) - shift), 3) for c in synced_clips(plan, voice)),
                 default=None)
    over = None if level is None else round(level["voice_db"] - level["music_db"], 1)
    inside = sum(inside_word(t + shift, words) for t in cuts)
    return dict(
        cue_id=voice["cue_id"],
        voice_over_music_db=over,
        clipped_words=clipped,
        picture_cuts_inside_words=inside,
        sync_offset_seconds=offset,
        passes=dict(
            audible=None if over is None else over >= MIN_VOICE_OVER_MUSIC_DB,
            no_clipped_words=not clipped,
            no_cut_inside_words=inside == 0,
            lips_in_sync=None if offset is None else offset <= MAX_SYNC_OFFSET_SECONDS,
        ),
    )
