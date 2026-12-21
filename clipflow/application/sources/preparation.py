"""Prepare a source once for every editing path: its shots with motion, then its transcript."""

import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Tuple, Union

from clipflow.observability import record_operation

PathLike = Union[str, Path]
shots_ready = ContextVar("shots_ready", default=None)


def ensure_shots(video: PathLike, catalog: PathLike) -> dict:
    """Return the source's shot analysis, cutting and storing it first when the catalog has none."""
    from clipflow.application.sources import indexing
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog, fingerprint_source

    source_id = fingerprint_source(video)
    snapshot = None
    if Path(catalog).is_file():
        with SourceCatalog(catalog) as database:
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
    if snapshot is None:
        indexing.index_source(video, catalog)
        with SourceCatalog(catalog) as database:
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
    return snapshot


def ensure_transcript(video: PathLike, catalog: PathLike) -> Tuple[dict, str]:
    """Return the source's transcript document and stored id; Whisper runs once, cached beside the catalog.

    :raises ValueError: The source has no readable dialogue audio or its transcript is invalid.
    """
    from clipflow.application.editing import dialogue_generation
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.contracts.speech import SpeechAnalysis
    from clipflow.dialogue.preparation.validation import validate_transcript
    from clipflow.dialogue.store import save_transcript

    # The transcription service keys its results by the resolved path.
    video = Path(video).resolve()
    source_id = fingerprint_source(video)
    # Beside the catalog, so a new run of the same source does not transcribe it again (live b047597c).
    document = dialogue_generation.load_or_transcribe_dialogue_document(
        video, None, cache_dir=Path(catalog).resolve().parent / "speech-cache", source_path_str=source_id
    )
    analysis = SpeechAnalysis.model_validate(document)
    validate_transcript(analysis)
    with SourceCatalog(catalog) as database:
        transcript_id = save_transcript(database.connection, source_id, analysis)
    return document, transcript_id


def prepare_source(video: PathLike, catalog: PathLike) -> Dict[str, Any]:
    """Make a source ready for every editing path: shots, then its transcript.

    :returns: ``shots``, ``lines``, ``seconds`` {shots, transcript}; ``transcript`` explains a source
        without usable speech, which still gets its shots.
    """
    clock = time.monotonic()
    snapshot = ensure_shots(video, catalog)
    seconds = dict(shots=round(time.monotonic() - clock, 1))
    record_operation("source.shots", time.monotonic() - clock, count=len(snapshot["shots"]))
    notify = shots_ready.get()
    if notify is not None:
        notify(len(snapshot["shots"]), seconds["shots"])
    clock = time.monotonic()
    try:
        document, _ = ensure_transcript(video, catalog)
        lines, note = sum(1 for s in document.get("segments", []) if str(s.get("text", "")).strip()), "ready"
    except ValueError as error:  # no speech is a usable music-only source, not a failure
        lines, note = 0, str(error)
    seconds["transcript"] = round(time.monotonic() - clock, 1)
    record_operation("source.transcript", time.monotonic() - clock, count=lines)
    return dict(shots=len(snapshot["shots"]), lines=lines, transcript=note, seconds=seconds)
