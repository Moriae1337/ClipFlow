"""Hide transcript segments whose recognition is unreliable before a model reads them."""

import re
from typing import Optional

from clipflow.contracts.speech import SpeechAnalysis

MIN_MEAN_WORD_PROBABILITY = 0.5
# Live 364ae26e: "大 ... 人の仇" had 10 s between its words; such a segment is glued from fragments.
MAX_WORD_GAP_SECONDS = 2.0
# A loop is long: "Line 111" or "あああ" can be speech, "おりゆうおりゆうおりゆう" is a Whisper loop.
_REPETITION_LOOP = re.compile(r"(.{1,4})\1{2,}")
MIN_LOOP_CHARS = 8


def unreliable_segments(analysis: SpeechAnalysis) -> dict[int, str]:
    """Return segment index -> reason for segments a model should not read as speech.

    Reasons are ``low_confidence``, ``broken_timing`` and ``repetition_loop``.
    """
    reasons: dict[int, str] = {}
    for index, segment in enumerate(analysis.segments):
        words, text = segment.words, "".join(segment.text.split())
        if words and sum(w.probability for w in words) / len(words) < MIN_MEAN_WORD_PROBABILITY:
            reasons[index] = "low_confidence"
        elif any(b.start - a.end > MAX_WORD_GAP_SECONDS for a, b in zip(words, words[1:])):
            reasons[index] = "broken_timing"
        elif any(len(m.group(0)) >= MIN_LOOP_CHARS for m in _REPETITION_LOOP.finditer(text)):
            reasons[index] = "repetition_loop"
    return reasons


def without_unreliable(window: dict, hidden: set[int]) -> Optional[dict]:
    """Return a copy of ``window`` without hidden segments, or ``None`` if a search hit is hidden.

    The stored transcript and its revision id are unchanged; only the model's view shrinks.
    """
    if any(i in hidden for i in window["match_segment_indexes"]):
        return None
    return {
        **window,
        "context_segment_indexes": [i for i in window["context_segment_indexes"] if i not in hidden],
        "segments": [s for s in window["segments"] if s["segment_index"] not in hidden],
    }
