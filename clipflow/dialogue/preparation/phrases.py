"""Build contiguous editorial voice options without inventing transcript text."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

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


def _padded_span(
    *,
    indexes: tuple[int, ...],
    text: str,
    raw_start: float,
    raw_end: float,
    previous_end: float,
    next_start: float,
    words: Sequence[Any],
    duration: float,
    word_range: Optional[tuple[int, int]] = None,
) -> DialoguePhraseSpan:
    """Pad a contiguous word/segment range without crossing neighboring speech."""
    start_pad = min(START_PADDING_SECONDS, max(0.0, raw_start - previous_end) / 2)
    end_pad = min(END_PADDING_SECONDS, max(0.0, next_start - raw_end) / 2)
    confidence = sum(word.probability for word in words) / len(words) if words else 0.5
    return DialoguePhraseSpan(
        indexes=indexes,
        text=text,
        start=max(0.0, raw_start - start_pad),
        end=min(duration, raw_end + end_pad),
        confidence=round(float(confidence), 3),
        word_range=word_range,
    )


def _word_char_spans(text: str, words: Sequence[Any]) -> Optional[list[tuple[int, int]]]:
    """Locate each non-empty word token sequentially inside the original segment text."""
    cursor = 0
    spans: list[tuple[int, int]] = []
    for word in words:
        token = word.word.strip()
        if not token:
            return None
        pos = text.find(token, cursor)
        if pos < 0:
            return None
        spans.append((pos, pos + len(token)))
        cursor = pos + len(token)
    return spans


def split_segment_words(
    analysis: SpeechAnalysis,
    segment_index: int,
    *,
    max_internal_silence: float = MAX_INTERNAL_SILENCE_SECONDS,
) -> list[DialoguePhraseSpan]:
    """Split one segment into whole-sentence units using original word timestamps.

    Long pauses add cut points, but a unit is kept only when it starts a sentence
    and ends with closing punctuation.

    :returns: Padded sub-spans referencing ``segment_index``, or an empty list when
        no valid word alignment allows safe splitting.
    """
    if type(segment_index) is not int or not 0 <= segment_index < len(analysis.segments):
        raise ValueError("Provide a valid segment index")
    if (
        type(max_internal_silence) not in (int, float)
        or not math.isfinite(max_internal_silence)
        or max_internal_silence <= 0
    ):
        raise ValueError("Internal silence threshold must be finite and positive")

    segment = analysis.segments[segment_index]
    words = segment.words
    if not segment.text.strip() or len(words) < 2:
        return []
    char_spans = _word_char_spans(segment.text, words)
    if char_spans is None:
        return []

    cuts = [0]
    for i, (left, right) in enumerate(zip(words, words[1:])):
        gap = right.start - left.end
        if gap > max_internal_silence or DialoguePhrasePolicy.boundary_status(left.word) == "closed":
            cuts.append(i + 1)
    cuts.append(len(words))
    if len(cuts) <= 2:
        return []

    result: list[DialoguePhraseSpan] = []
    for start_w, stop_w in zip(cuts, cuts[1:]):
        char_start = char_spans[start_w][0]
        if stop_w == len(words):
            char_end = len(segment.text.rstrip())
        else:
            char_end = char_spans[stop_w - 1][1]
            while char_end < char_spans[stop_w][0] and not segment.text[char_end].isspace():
                char_end += 1
        chunk_text = segment.text[char_start:char_end].strip()
        if not chunk_text:
            continue
        # A pause alone is not a thought boundary: keep only whole sentences.
        starts_sentence = start_w == 0 or DialoguePhrasePolicy.boundary_status(words[start_w - 1].word) == "closed"
        if not starts_sentence or DialoguePhrasePolicy.boundary_status(chunk_text) != "closed":
            continue
        prev_end = (
            words[start_w - 1].end
            if start_w > 0
            else (analysis.segments[segment_index - 1].end if segment_index > 0 else 0.0)
        )
        next_start = (
            words[stop_w].start
            if stop_w < len(words)
            else (
                analysis.segments[segment_index + 1].start
                if segment_index + 1 < len(analysis.segments)
                else analysis.duration
            )
        )
        span = _padded_span(
            indexes=(segment_index,),
            text=chunk_text,
            raw_start=words[start_w].start,
            raw_end=words[stop_w - 1].end,
            previous_end=prev_end,
            next_start=next_start,
            words=words[start_w:stop_w],
            duration=analysis.duration,
            word_range=(start_w, stop_w),
        )
        if span.end > span.start:
            result.append(span)
    return result


def segment_word_subunits(
    analysis: SpeechAnalysis,
    segment_index: int,
    *,
    max_duration: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Format intact word-bounded sub-units of one segment for model selection."""
    units: list[dict[str, Any]] = []
    for sub in split_segment_words(analysis, segment_index):
        if DialoguePhrasePolicy.boundary_status(sub.text) == "open":
            continue
        if sub.end - sub.start < MIN_PHRASE_SECONDS:
            continue
        if max_duration is not None and sub.end - sub.start > max_duration:
            continue
        if sub.word_range is None:
            continue
        units.append(
            {
                "word_range": list(sub.word_range),
                "text": sub.text,
                "start": round(sub.start, 3),
                "end": round(sub.end, 3),
            }
        )
    return units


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
        """Build padded single-segment, sub-segment and adjacent-pair phrase options.

        :returns: Source-second spans with indexes into analysis.segments; alternatives
            may overlap and preserve the transcript's original text order.
        """
        spans = []
        segments = analysis.segments
        for index, segment in enumerate(segments):
            if not segment.text.strip():
                continue
            subspans = [
                sub
                for sub in split_segment_words(analysis, index)
                if self.boundary_status(sub.text) != "open"
            ]
            if self._has_long_silence(segment):
                # An ASR segment spanning a large silence is not a compact phrase;
                # retain any complete word-bounded thoughts inside it instead.
                spans.extend(subspans)
                continue
            if self.boundary_status(segment.text) == "open":
                spans.extend(subspans)
                continue
            spans.append(self._span(analysis, (index,)))
            spans.extend(subspans)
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

    def span_for(
        self,
        analysis: SpeechAnalysis,
        indexes: tuple[int, ...],
        *,
        word_range: Optional[tuple[int, int]] = None,
        max_internal_silence: float = MAX_INTERNAL_SILENCE_SECONDS,
    ) -> DialoguePhraseSpan:
        """Resolve an intact segment range or one validated word sub-unit."""
        if word_range is None:
            return self._span(analysis, indexes)
        if len(indexes) != 1:
            raise ValueError("Word sub-range selection applies to a single segment")
        for sub in split_segment_words(analysis, indexes[0], max_internal_silence=max_internal_silence):
            if sub.word_range == word_range and self.boundary_status(sub.text) != "open":
                return sub
        raise ValueError("Selected word range is not an intact sentence or pause unit")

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
        words = [word for index in indexes for word in analysis.segments[index].words]
        return _padded_span(
            indexes=indexes,
            text=" ".join(analysis.segments[index].text.strip() for index in indexes),
            raw_start=start,
            raw_end=end,
            previous_end=previous_end,
            next_start=next_start,
            words=words,
            duration=analysis.duration,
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
