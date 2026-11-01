"""Speech cache validation and hit/miss behavior owned by dialogue."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.ports import CacheStore


def speech_for(
    store: CacheStore,
    entry: Path,
    source: Path,
    settings: Mapping[str, Any],
    transcribe: Callable[[], Optional[SpeechAnalysis]],
    annotate_trace: Callable[..., Any],
    logger: logging.Logger,
) -> Optional[SpeechAnalysis]:
    """Reuse a transcript or transcribe once, retaining the durable source path.

    :param transcribe: Called on misses; exceptions and cancellation propagate.
    :returns: Retained or computed transcript, or None for unreadable audio.
    """
    annotate_trace(source=source.name, settings=settings)
    try:
        analysis: Optional[SpeechAnalysis] = SpeechAnalysis.model_validate_json(
            entry.read_text(encoding="utf-8")
        )
    except (OSError, ValueError, TypeError):
        analysis = None

    if analysis is not None:
        # The extracted WAV was temporary; retain a durable source reference.
        analysis.file_path = str(source)
        store._touch(entry)
        annotate_trace(cache_hit=True, segment_count=len(analysis.segments))
        logger.info("Speech analysis cache hit: %s (%d segments)", source.name, len(analysis.segments))
        return analysis

    annotate_trace(cache_hit=False)
    logger.info("Speech analysis cache miss: %s; running Whisper", source.name)
    analysis = transcribe()
    if analysis is None:
        annotate_trace(readable_audio=False)
        return None

    analysis.file_path = str(source)
    annotate_trace(segment_count=len(analysis.segments))
    try:
        store._write_atomic(entry, analysis.model_dump_json().encode("utf-8"))
    except OSError as error:
        logger.warning("Could not save speech analysis cache: %s", error)

    return analysis
