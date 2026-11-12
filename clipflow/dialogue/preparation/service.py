"""Coordinate source collection and dialogue option preparation."""

import logging
import traceback
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.constants import DEFAULT_MAX_PHRASE_SECONDS
from clipflow.dialogue.models import DialogueOption, SourceTranscripts
from clipflow.dialogue.ports import DialogueTranscriber
from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy
from clipflow.tracing import annotate_trace, traced


def _clear_inference_frames(error: Exception) -> None:
    """Retain error provenance without keeping completed inference-frame locals alive."""
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending.extend(item for item in (current.__cause__, current.__context__) if item is not None)


class DialoguePreparationService:
    """Prepare dialogue from all supplied videos, including those without scenes."""

    def __init__(self, transcriber: DialogueTranscriber) -> None:
        self.transcriber = transcriber

    @traced("audio.transcribe_sources")
    def transcribe_sources(
        self,
        video_paths: Sequence[Path],
        *,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> SourceTranscripts:
        """Recognize unique sources serially, deferring ordinary errors to ordered binding.

        :param should_stop: Stop before starting another source after caller cancellation.
        :returns: Resolved source paths mapped to full transcripts, unreadable audio or errors.
        """
        transcripts: dict[str, Union[SpeechAnalysis, Exception, None]] = {}
        for video_path in video_paths:
            if should_stop is not None and should_stop():
                break
            path = str(video_path.resolve())
            if path in transcripts:
                continue
            try:
                transcripts[path] = self.transcriber.transcribe(path)
            except Exception as error:
                _clear_inference_frames(error)
                transcripts[path] = error
        annotate_trace(source_count=len(transcripts))
        return transcripts

    def close(self) -> None:
        """Release recognition resources when the service owner finishes preparation."""
        close = getattr(self.transcriber, "close", None)
        if callable(close):
            close()

    def prepare(
        self,
        video_paths: Sequence[Path],
        candidates: Sequence[CandidateSegment],
        *,
        max_phrase_duration: float,
        transcripts: Optional[SourceTranscripts] = None,
    ) -> List[DialogueOption]:
        """Collect unique video sources and prepare their transcript phrases.

        :param max_phrase_duration: Maximum eligible phrase length in seconds.
        :param transcripts: Optional complete source evidence collected before scene analysis.
        Sources without retained visual candidates remain eligible for dialogue.
        """
        sources_by_path: dict[str, set[str]] = {}
        for candidate in candidates:
            path = str(Path(candidate.file_path).resolve())
            sources_by_path.setdefault(path, set()).add(candidate.asset_id)
        # Speech remains eligible even when visual extraction kept no candidates.
        for video_path in video_paths:
            sources_by_path.setdefault(str(video_path.resolve()), set())
        source_assets = [(path, sorted(asset_ids)) for path, asset_ids in sources_by_path.items()]
        return prepare_dialogue_options(
            source_assets,
            max_phrase_duration=max_phrase_duration,
            transcriber=self.transcriber,
            transcripts=transcripts,
        )


logger = logging.getLogger(__name__)


@traced("audio.prepare_dialogue_options")
def prepare_dialogue_options(
    source_assets: List[Tuple[str, List[str]]],
    max_phrase_duration: float = DEFAULT_MAX_PHRASE_SECONDS,
    *,
    transcriber: DialogueTranscriber,
    transcripts: Optional[SourceTranscripts] = None,
) -> List[DialogueOption]:
    """Prepare source-coordinate phrases before separation.

    :param source_assets: Ordered (video path, asset IDs) pairs; the first ID
        identifies each source, or a positional ID is generated when absent.
    :param max_phrase_duration: Maximum phrase length in seconds.
    :returns: Options in source order with indexes into each full transcript.
    Unreadable audio is skipped; transcriber recognition failures propagate.
    """
    policy = DialoguePhrasePolicy(max_duration=max_phrase_duration)
    options: List[DialogueOption] = []

    for source_index, (video_path, asset_ids) in enumerate(source_assets):
        source_id = asset_ids[0] if asset_ids else f"source_{source_index:02d}"
        if transcripts is not None and video_path in transcripts:
            analysis = transcripts[video_path]
            if isinstance(analysis, Exception):
                raise analysis
        else:
            analysis = transcriber.transcribe(video_path)
        if analysis is None:
            continue
        if not analysis.segments:
            logger.info("No speech found in %s", video_path)
            continue

        transcript = tuple(
            {
                "segment_index": index,
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text.strip(),
                "boundary_status": policy.boundary_status(segment.text),
            }
            for index, segment in enumerate(analysis.segments)
        )
        for phrase in policy.build(analysis):
            first, last = phrase.indexes[0], phrase.indexes[-1]
            suffix = f"_{last:04d}" if first != last else ""
            if phrase.word_range is not None:
                suffix += f"_w{phrase.word_range[0]:04d}_{phrase.word_range[1]:04d}"
            options.append(
                DialogueOption(
                    cue_id=f"dialogue_{source_index:02d}_{first:04d}{suffix}",
                    source_id=source_id,
                    text=phrase.text,
                    source_start=phrase.start,
                    source_end=phrase.end,
                    source_video_path=str(Path(video_path).resolve()),
                    source_duration=analysis.duration,
                    confidence=phrase.confidence,
                    context_before=analysis.segments[first - 1].text.strip() if first else "",
                    context_after=analysis.segments[last + 1].text.strip()
                    if last + 1 < len(analysis.segments)
                    else "",
                    source_segments=transcript,
                    segment_indexes=phrase.indexes,
                )
            )

    annotate_trace(source_count=len(source_assets), available_phrases=len(options))
    logger.info(
        "Dialogue transcription: %d eligible phrases from %d sources", len(options), len(source_assets)
    )
    return options
