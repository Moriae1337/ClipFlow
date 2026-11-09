"""Turn placed original voice words into soft cut preferences on the music clock."""

from typing import Mapping, Sequence

# Initial tunable weights, comparable to the 0.25 x accent bonus for music events.
WORD_CUT_PENALTY = 0.5
PAUSE_CUT_BONUS = 0.15
SENTENCE_CUT_BONUS = 0.25
# Whisper word edges drift by roughly 80 ms, so only word cores are penalised.
WORD_EDGE_TOLERANCE_SECONDS = 0.04
MIN_PAUSE_SECONDS = 0.1
SENTENCE_ENDINGS = (".", "!", "?", "。", "！", "？")


def speech_cut_preferences(
    voices: Sequence[Mapping],
    words_by_cue: Mapping[str, Sequence[tuple[float, float, str]]],
) -> tuple[list[tuple[float, float, float]], dict[float, float]]:
    """Map placed voice words to music-clock cut penalties and boundary bonuses.

    :param voices: Placed cues with ``cue_id``, ``source_start`` and music-clock ``timeline_start``.
    :param words_by_cue: Source-time ``(start, end, text)`` words per cue, in spoken order.
    :returns: ``avoid_spans`` and ``preferred_cuts`` for ``time_ordered_sequence``.
    """
    avoid: list[tuple[float, float, float]] = []
    preferred: dict[float, float] = {}
    for voice in voices:
        shift = voice["timeline_start"] - voice["source_start"]
        words = list(words_by_cue.get(voice["cue_id"], ()))
        for start, end, _ in words:
            core_start = start + shift + WORD_EDGE_TOLERANCE_SECONDS
            core_end = end + shift - WORD_EDGE_TOLERANCE_SECONDS
            if core_end > core_start:
                avoid.append((core_start, core_end, WORD_CUT_PENALTY))
        for (_, end, text), (start, _, _) in zip(words, words[1:]):
            middle = round((end + start) / 2 + shift, 6)
            if text.rstrip().endswith(SENTENCE_ENDINGS):
                bonus = SENTENCE_CUT_BONUS
            elif start - end >= MIN_PAUSE_SECONDS:
                bonus = PAUSE_CUT_BONUS
            else:
                bonus = 0.0
            preferred[middle] = max(preferred.get(middle, 0.0), bonus)
    return avoid, preferred
