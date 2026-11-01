"""Build contiguous editorial voice options without inventing transcript text."""

import math
from typing import Dict, List

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue.constants import (
    DEFAULT_MAX_PHRASE_SECONDS,
    END_PADDING_SECONDS,
    MAX_INTERNAL_SILENCE_SECONDS,
    MAX_JOIN_GAP_SECONDS,
    MIN_PHRASE_SECONDS,
    START_PADDING_SECONDS,
)
from clipflow.dialogue.models import DialogueOption, DialoguePhraseSpan


class DialoguePhrasePolicy:
    """Build bounded phrases without removing intervening source audio."""

    def __init__(
        self, max_duration: float = DEFAULT_MAX_PHRASE_SECONDS, max_join_gap: float = MAX_JOIN_GAP_SECONDS
    ) -> None:
        self.max_duration = max_duration
        self.max_join_gap = max_join_gap

    @staticmethod
    def boundary_status(text: str) -> str:
        """Classify punctuation as a closed, open or uncertain phrase boundary."""
        clean = text.strip().rstrip("\"'”’")
        if clean.endswith(("-", "—", "…", "...")):
            return "open"
        return "closed" if clean.endswith((".", "!", "?", "。", "！", "？")) else "uncertain"

    def _can_join(self, segment: SpeechSegment, following: SpeechSegment) -> bool:
        """Check whether two consecutive segments form a cohesive closed phrase."""
        gap = following.start - segment.end
        return (
            0 <= gap <= self.max_join_gap
            and bool(following.text.strip())
            and self.boundary_status(segment.text) == "closed"
            and self.boundary_status(following.text) == "closed"
            and not self._has_long_silence(following)
        )

    def build(self, analysis: SpeechAnalysis) -> list[DialoguePhraseSpan]:
        """Build padded single-segment and adjacent-pair phrase options.

        :returns: Source-second spans with indexes into analysis.segments; alternatives
            may overlap and preserve the transcript's original text order.
        """
        spans = []
        segments = analysis.segments
        for index, segment in enumerate(segments):
            if not segment.text.strip() or self.boundary_status(segment.text) == "open":
                continue
            if self._has_long_silence(segment):
                # An ASR segment spanning a large silence is not a compact phrase.
                # Retain it in source context instead of splicing out the gap.
                continue
            spans.append(self._span(analysis, (index,)))
            if index + 1 < len(segments):
                following = segments[index + 1]
                if self._can_join(segment, following):
                    # Preserve original chronology, intervening audio and pauses.
                    # This may contain an exchange; never assume a single speaker.
                    spans.append(self._span(analysis, (index, index + 1)))
        return [
            span
            for span in spans
            if math.isfinite(span.start)
            and math.isfinite(span.end)
            and MIN_PHRASE_SECONDS <= span.end - span.start <= self.max_duration
        ]

    @staticmethod
    def _has_long_silence(segment: SpeechSegment) -> bool:
        """Detect excessive gaps between consecutive recognized words."""
        return any(
            right.start - left.end > MAX_INTERNAL_SILENCE_SECONDS
            for left, right in zip(segment.words, segment.words[1:])
        )

    def _span(self, analysis: SpeechAnalysis, indexes: tuple[int, ...]) -> DialoguePhraseSpan:
        """Pad a contiguous source span without crossing its neighboring segments."""
        first, last = analysis.segments[indexes[0]], analysis.segments[indexes[-1]]
        start = first.words[0].start if first.words else first.start
        end = last.words[-1].end if last.words else last.end
        previous_end = analysis.segments[indexes[0] - 1].end if indexes[0] else 0.0
        next_start = (
            analysis.segments[indexes[-1] + 1].start
            if indexes[-1] + 1 < len(analysis.segments)
            else analysis.duration
        )
        start_pad = min(START_PADDING_SECONDS, max(0, start - previous_end) / 2)
        end_pad = min(END_PADDING_SECONDS, max(0, next_start - end) / 2)
        words = [word for index in indexes for word in analysis.segments[index].words]
        confidence = sum(word.probability for word in words) / len(words) if words else 0.5
        return DialoguePhraseSpan(
            indexes=indexes,
            text=" ".join(analysis.segments[index].text.strip() for index in indexes),
            start=max(0, start - start_pad),
            end=min(analysis.duration, end + end_pad),
            confidence=round(float(confidence), 3),
        )


def dialogue_options_for_llm(options: List[DialogueOption]) -> List[Dict[str, object]]:
    """Serialize phrase metadata while excluding local file paths.

    :returns: Options in input order, with the full transcript attached only
        to the first option for each source; timings remain in source seconds.
    """
    serialized, seen_sources = [], set()
    for option in options:
        value = {
            "cue_id": option.cue_id,
            "source_id": option.source_id,
            "text": option.text,
            "duration": round(option.source_end - option.source_start, 2),
            "confidence": option.confidence,
            "source_start": round(option.source_start, 3),
            "source_end": round(option.source_end, 3),
            "context_before": option.context_before,
            "context_after": option.context_after,
            "segment_indexes": list(option.segment_indexes),
            "boundary_status": DialoguePhrasePolicy.boundary_status(option.text),
        }
        if option.source_id not in seen_sources and option.source_segments:
            value["source_transcript"] = list(option.source_segments)
            seen_sources.add(option.source_id)
        serialized.append(value)
    return serialized
