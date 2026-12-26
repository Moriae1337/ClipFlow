"""Prepare a video once: shots, speech and their validation."""

import logging
import math
import time
import wave
from contextvars import ContextVar, copy_context
from dataclasses import asdict
from pathlib import Path
from threading import Thread
from typing import Any, Callable, Dict, Optional, Tuple, Union
from uuid import uuid4

from clipflow.core.contracts.media import CandidateSegment
from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.files import file_digest
from clipflow.core.processes import record_operation
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue.transcript_cache import SpeechCache
from clipflow.source.inventory import probe_video
from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION
from clipflow.source.scenes.shot_windows import analyze_source_any_rate, window_version

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def transcribe_document(video, *, cache_dir):
    """Return the transcript document of a source, recognizing it once per cache.

    Raises:
        ValueError: The source has no readable dialogue audio.
    """
    from clipflow.source.dialogue.whisper import SourceDialogueTranscriber

    transcriber = SourceDialogueTranscriber(cache=SpeechCache(Path(cache_dir), identify=fingerprint_source))
    try:
        analysis = transcriber.transcribe(str(Path(video).resolve()))
    finally:
        transcriber.close()
    if analysis is None:
        raise ValueError("Source has no readable dialogue audio")
    if Path(analysis.file_path).resolve() != Path(video).resolve():
        raise ValueError("Transcript belongs to a different source")
    return analysis.model_dump()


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


def index_source(video_path: PathLike, catalog_path: PathLike, *, workers=8):
    """Persist one source, reusing any complete catalog analysis of the same content.

    New sources are cut by parallel constant-frame-rate windows; variable-frame-rate sources are
    cut from a cached CFR proxy next to the catalog, keeping original identity and seconds.

    Args:
        workers: Concurrent decode windows for a new analysis (1–16).

    Raises:
        ValueError: Changed or variable-frame-rate source, incomplete evidence or unsafe destination.
    """
    source = Path(video_path).resolve()
    if source == Path(catalog_path).resolve():
        raise ValueError("Catalog destination must differ from the source video")
    digest = fingerprint_source(source)
    with SourceCatalog(catalog_path) as catalog:
        # Legacy and windowed analyses are both reusable; library upgrades must not re-cut a source.
        existing = catalog.get_source_analysis(digest, SOURCE_ANALYSIS_VERSION)
        profiles = None
        if existing:
            candidates = [
                CandidateSegment.model_validate({**shot["candidate"], "file_path": str(source)})
                for shot in existing["shots"]
            ]
            version, origin = existing["analysis_version"], "catalog"
        else:
            proxies = Path(catalog_path).resolve().parent / "proxies"
            measured = analyze_source_any_rate(source, digest, probe_video(source), proxies, workers=workers)
            if fingerprint_source(source) != digest:
                raise ValueError("Source changed during analysis")
            if not measured.complete or len(measured.motion_profiles) != len(measured.candidates):
                raise ValueError("Incomplete source motion evidence or scene detection")
            candidates = measured.candidates
            profiles = [asdict(profile) for profile in measured.motion_profiles]
            version, origin = window_version(), "analysis"
        snapshot = catalog.import_source(
            source,
            candidates,
            analysis_version=version,
            motion_profiles=profiles,
            expected_digest=digest,
        )
    return {**snapshot, "indexing_origin": origin}


shots_ready: ContextVar[Optional[Callable[[int, float], None]]] = ContextVar("shots_ready", default=None)


def known_shots(video: PathLike, catalog: PathLike) -> dict | None:
    """Return the stored shot analysis of a source, or `None` when the catalog has none."""
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    if not Path(catalog).is_file():
        return None
    with SourceCatalog(catalog) as database:
        return database.get_source_analysis(fingerprint_source(video), SOURCE_ANALYSIS_VERSION)


def speech_cache(catalog: PathLike) -> Path:
    """Return the transcript cache beside a catalog, so a new run does not recognize the same source again."""
    return Path(catalog).resolve().parent / "speech-cache"


def ensure_shots(video: PathLike, catalog: PathLike) -> dict:
    """Return the source's shot analysis, cutting and storing it first when the catalog has none."""
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog, adopt_earlier
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    snapshot = known_shots(video, catalog)
    if snapshot is None:
        source_id = fingerprint_source(video)
        if not adopt_earlier(source_id, catalog):
            index_source(video, catalog)
        with SourceCatalog(catalog) as database:
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
    return snapshot


def ensure_transcript(video: PathLike, catalog: PathLike) -> Tuple[dict, str]:
    """Return the source's transcript document and stored id; Whisper runs once, cached beside the catalog.

    Raises:
        ValueError: The source has no readable dialogue audio or its transcript is invalid.
    """
    from clipflow.core.contracts.sound.speech import SpeechAnalysis
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.dialogue.transcript_store import save_transcript

    # The transcription service keys its results by the resolved path.
    video = Path(video).resolve()
    source_id = fingerprint_source(video)
    document = transcribe_document(video, cache_dir=speech_cache(catalog))
    analysis = SpeechAnalysis.model_validate(document)
    validate_transcript(analysis)
    with SourceCatalog(catalog) as database:
        transcript_id = save_transcript(database.connection, source_id, analysis)
    return document, transcript_id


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
            transcribe_document(video, cache_dir=speech_cache(catalog))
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
    early = None if known_shots(video, catalog) else _recognize_early(Path(video).resolve(), Path(catalog))
    snapshot = ensure_shots(video, catalog)
    seconds = dict(shots=round(time.monotonic() - clock, 1))
    record_operation("source.shots", time.monotonic() - clock, count=len(snapshot["shots"]))
    notify = shots_ready.get()
    if notify is not None:
        notify(len(snapshot["shots"]), seconds["shots"])
    clock = time.monotonic()
    if early is not None:
        early.join()
    try:
        document, _ = ensure_transcript(video, catalog)
        lines, note = sum(1 for s in document.get("segments", []) if str(s.get("text", "")).strip()), "ready"
    except ValueError as error:  # no speech is a usable music-only source, not a failure
        lines, note = 0, str(error)
    seconds["transcript"] = round(time.monotonic() - clock, 1)
    record_operation("source.transcript", time.monotonic() - clock, count=lines)
    return dict(shots=len(snapshot["shots"]), lines=lines, transcript=note, seconds=seconds)
