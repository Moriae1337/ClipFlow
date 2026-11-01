"""Validate original transcript clocks and word boundaries."""

import math

from clipflow.contracts.speech import SpeechAnalysis


def validate_transcript(analysis: SpeechAnalysis) -> None:
    """Reject invalid source clocks, ordering and word confidence bounds."""
    if not math.isfinite(analysis.duration) or analysis.duration <= 0:
        raise ValueError("Invalid transcript duration/timestamps")

    previous = previous_end = -1.0
    for segment in analysis.segments:
        if (
            not all(math.isfinite(t) for t in (segment.start, segment.end))
            or not 0 <= segment.start < segment.end <= analysis.duration
            or segment.start < previous
            or segment.end < previous_end
        ):
            raise ValueError("Invalid or unordered transcript timestamps")

        previous = segment.start
        previous_end = segment.end
        word_start = segment.start
        word_end = segment.start

        for word in segment.words:
            if (
                not all(math.isfinite(t) for t in (word.start, word.end, word.probability))
                or not word_start <= word.start <= word.end <= segment.end
                or word.end < word_end
                or not 0 <= word.probability <= 1
            ):
                raise ValueError("Invalid word timestamps or confidence bounds")

            word_start = word.start
            word_end = word.end
