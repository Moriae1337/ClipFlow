"""Prepare a video once: shots, speech and their validation."""

import logging
import math
import time
import wave
from contextvars import ContextVar, copy_context
from dataclasses import asdict
from pathlib import Path
from threading import Thread
from typing import Any, Callable, Dict, Optional, Union
from uuid import uuid4

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.files import file_digest
from clipflow.core.processes import record_operation
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue.transcript_store import SpeechCache, save_transcript
from clipflow.source.inventory import probe_video
from clipflow.source.scenes.shot_windows import analyze_source_any_rate, window_version

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def transcribe_document(video, *, cache_dir) -> SpeechAnalysis:
    """Return the transcript document of a source, recognizing it once per cache.

    Raises:
        ValueError: The source has no readable dialogue audio.
    """
    from clipflow.source.dialogue.whisper import SourceDialogueTranscriber

    transcriber = SourceDialogueTranscriber(cache=SpeechCache(Path(cache_dir)))
    try:
        analysis = transcriber.transcribe(str(Path(video).resolve()))
    finally:
        transcriber.close()
    if analysis is None:
        raise ValueError("Source has no readable dialogue audio")
    if Path(analysis.file_path).resolve() != Path(video).resolve():
        raise ValueError("Transcript belongs to a different source")
    return analysis


def isolate_verified_dialogue_stems(options, directory):
    """Isolate selected dialogue into an owned directory and verify complete WAV coverage.

    Returns:
        Cue ids mapped to stem records with their file hash.
    """
    from clipflow.source.dialogue.demucs import DemucsDialogueSeparator

    target = Path(directory) / ("stems-" + uuid4().hex)
    target.mkdir()
    stems = DemucsDialogueSeparator().isolate(options, target)
    if set(stems) != {o.cue_id for o in options}:
        raise ValueError("Complete selected-story stem coverage is required")
    records = {}
    for option in options:
        stem = stems[option.cue_id]
        asset = Path(stem.asset_path)
        if asset.is_symlink() or not asset.is_file() or asset.resolve().parent != target.resolve():
            raise ValueError("Voice stem must be an owned local asset")
        if (
            not all(math.isfinite(t) for t in (stem.source_start, stem.source_end))
            or stem.source_start < 0
            or abs(stem.source_end - stem.source_start - (option.source_end - option.source_start)) > 1e-6
        ):
            raise ValueError("Voice stem must preserve the complete selected interval")
        with wave.open(str(asset)) as wav:
            length = wav.getnframes() / wav.getframerate()
            tolerance = 2 / wav.getframerate()
        if stem.source_end > length + tolerance:
            raise ValueError("Voice stem is truncated; complete interval required")
        records[option.cue_id] = dict(asdict(stem), sha256=file_digest(asset))
    return records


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


shots_ready: ContextVar[Optional[Callable[[int, float], None]]] = ContextVar("shots_ready", default=None)


def _prepare_shots(video: Path, catalog: Path) -> tuple[int, Thread | None]:
    """Reuse published shots or start speech recognition alongside a new analysis."""
    if video == catalog:
        raise ValueError("Catalog destination must differ from the source video")
    digest = fingerprint_source(video)
    with SourceCatalog(catalog) as database:
        count = database.shot_count(digest)
        if count is not None:
            return count, None

        early = _recognize_early(video, catalog)
        if database.adopt_earlier(digest):
            count = database.shot_count(digest)
            if count is not None:
                return count, early

        measured = analyze_source_any_rate(video, digest, probe_video(video), catalog.parent / "proxies")
        if fingerprint_source(video) != digest:
            raise ValueError("Source changed during analysis")
        if not measured.complete or len(measured.motion_profiles) != len(measured.candidates):
            raise ValueError("Incomplete source motion evidence or scene detection")
        database.import_source(
            video,
            measured.candidates,
            analysis_version=window_version(),
            motion_profiles=[asdict(profile) for profile in measured.motion_profiles],
            expected_digest=digest,
        )
        return len(measured.candidates), early


def ensure_transcript(video: Path, catalog: Path) -> int:
    """Store validated speech and count nonempty lines."""
    source_id = fingerprint_source(video)
    analysis = transcribe_document(video, cache_dir=catalog.parent / "speech-cache")
    validate_transcript(analysis)
    with SourceCatalog(catalog) as database:
        save_transcript(database.connection, source_id, analysis)
    return sum(1 for segment in analysis.segments if segment.text.strip())


def _recognize_early(video: Path, catalog: Path) -> Thread | None:
    """Recognize speech on the card while the processor looks for shots.

    `ensure_transcript` then finds the result in its cache, and reports any error this attempt met. Without a
    card both steps need the processor, so shots go first and the agent can start sooner.
    """
    from clipflow.source.dialogue.whisper import FasterWhisperEngine

    if not FasterWhisperEngine().has_cuda():
        return None

    def recognize():
        try:
            transcribe_document(video, cache_dir=catalog.parent / "speech-cache")
        except Exception as error:
            logger.info("Early speech recognition stopped: %s", error)

    thread = Thread(target=copy_context().run, args=(recognize,), name="clipflow-early-speech", daemon=True)
    thread.start()
    return thread


def prepare_source(video: PathLike, catalog: PathLike) -> Dict[str, Any]:
    """Make a source ready for every editing path: its shots and its transcript.

    Returns:
        `shots`, `lines`, `seconds` {shots, transcript}, where the transcript counts only the time after the
        shots; `transcript` explains a source without usable speech, which still gets its shots.
    """
    clock = time.monotonic()
    video, catalog = Path(video).resolve(), Path(catalog).resolve()
    count, early = _prepare_shots(video, catalog)
    seconds = dict(shots=round(time.monotonic() - clock, 1))
    record_operation("source.shots", time.monotonic() - clock, count=count)
    notify = shots_ready.get()
    if notify is not None:
        notify(count, seconds["shots"])
    clock = time.monotonic()
    if early is not None:
        early.join()
    try:
        lines, note = ensure_transcript(video, catalog), "ready"
    except ValueError as error:  # no speech is a usable music-only source, not a failure
        lines, note = 0, str(error)
    seconds["transcript"] = round(time.monotonic() - clock, 1)
    record_operation("source.transcript", time.monotonic() - clock, count=lines)
    return dict(shots=count, lines=lines, transcript=note, seconds=seconds)
