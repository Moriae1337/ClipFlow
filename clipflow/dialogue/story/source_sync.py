"""Pick the source-synced opening of a dialogue line: own shot, first phrase and beat cuts."""

from typing import Optional, Sequence

from clipflow.dialogue.story.speech_cuts import (
    MIN_PAUSE_SECONDS,
    SENTENCE_ENDINGS,
    WORD_EDGE_TOLERANCE_SECONDS,
)

MAX_VOICE_LEAD_SECONDS = 0.3
MAX_PICTURE_PREROLL_SECONDS = 0.5


def own_shot(
    source_start: float, source_end: float, shots: Sequence[tuple[float, float]]
) -> Optional[tuple[float, float]]:
    """Return the source shot that overlaps the voice most, or ``None`` without overlap."""

    def overlap(shot: tuple[float, float]) -> float:
        return min(shot[1], source_end) - max(shot[0], source_start)

    best = max(shots, key=overlap, default=None)
    return best if best is not None and overlap(best) > 0 else None


def sync_span(
    source_start: float, phrase_end: float, shots: Sequence[tuple[float, float]]
) -> Optional[tuple[float, float]]:
    """Return the original span from the shot where the voice starts to the shot where its first phrase ends.

    The original's own cuts inside the span stay, so the picture is the moment the voice was
    recorded over. Live 96d7af19: both lines started on the shot before the longest one.
    :returns: ``None`` when no shot contains the voice start.
    """
    ordered = sorted(shots)
    first = next((i for i, s in enumerate(ordered) if s[0] <= source_start < s[1]), None)
    if first is None:
        return None
    last = first
    while (
        last + 1 < len(ordered)
        and ordered[last][1] < phrase_end
        and abs(ordered[last + 1][0] - ordered[last][1]) < 0.05
    ):
        last += 1
    return ordered[first][0], ordered[last][1]


def first_phrase_end(
    words: Sequence[tuple[float, float, str]], sync_until_text: Optional[str] = None
) -> tuple[float, str]:
    """Return the source end of the first phrase and which rule found it.

    :param words: Source-time ``(start, end, text)`` words of one cue, in spoken order.
    :param sync_until_text: Model-marked first phrase; used only if it ends on a word boundary.
    :returns: ``(source_seconds, "marked" | "pause" | "whole_line")``.
    """
    if sync_until_text:
        mark, spoken = "".join(sync_until_text.split()), ""
        for _, end, text in words:
            spoken += "".join(text.split())
            if spoken == mark:
                return end, "marked"
            if not mark.startswith(spoken):
                break
    for (_, end, text), (start, _, _) in zip(words, words[1:]):
        if text.rstrip().endswith(SENTENCE_ENDINGS) or start - end >= MIN_PAUSE_SECONDS:
            return end, "pause"
    return words[-1][1], "whole_line"


def sync_window(
    shift: float,
    voice_start: float,
    shot: tuple[float, float],
    phrase_end: float,
    events: Sequence[float],
    words: Sequence[tuple[float, float, str]] = (),
) -> Optional[tuple[float, float]]:
    """Return music-clock cut-in and cut-out of the synced clip, or ``None`` without a cut-in event.

    :param shift: ``timeline - source`` of the placed voice; the picture uses the same shift.
    :param voice_start: Voice start on the music clock.
    :param shot: Own shot in source seconds; the clip never leaves it.
    :param phrase_end: First-phrase end in source seconds.
    :param events: Sorted beat and onset times on the music clock.
    :param words: Source-time words of the cue; the cut-out skips beats inside word cores.
    """
    shot_start, shot_end = shot[0] + shift, shot[1] + shift
    cut_ins = [
        t
        for t in events
        if max(shot_start, voice_start - MAX_PICTURE_PREROLL_SECONDS)
        <= t
        <= min(voice_start + MAX_VOICE_LEAD_SECONDS, shot_end)
    ]
    if not cut_ins:
        return None
    cut_in = min(cut_ins, key=lambda t: abs(t - voice_start))
    cores = [
        (s + shift + WORD_EDGE_TOLERANCE_SECONDS, e + shift - WORD_EDGE_TOLERANCE_SECONDS)
        for s, e, _ in words
    ]
    phrase_out = phrase_end + shift
    beats = (
        t
        for t in events
        if phrase_out <= t <= shot_end and t > cut_in and not any(a < t < b for a, b in cores)
    )
    # A picture cut mid-word looks careless even under continuous voice, so an off-beat
    # cut on the phrase end beats an on-beat cut inside a word; the shot end caps both.
    return cut_in, next(beats, min(phrase_out, shot_end))
