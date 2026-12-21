"""Tools for an agent that edits by itself: look at the source, try a cut, read its problems."""

import functools
import json
import math
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from clipflow.application.editing import speech_review
from clipflow.application.editing.dialogue_review import requires_isolation_review
from clipflow.application.editing.preflight import MOSTLY_SPEECH
from clipflow.application.editing.speech_review import cut_artifact as cut_artifact
from clipflow.contracts.retiming import preview_frame
from clipflow.dialogue.story.source_speech import source_speech_fraction
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning.sequence_timing import cut_min_hold

PathLike = Union[Path, str]
# Shots on one look; past it the list is thinned and the agent zooms into a narrower range.
LOOK_SHOTS = 48
SHEET_FRAMES = 16
CUT_SHEET_CLIPS = 10
SHOT_ID_CHARS = 12


def transcript_snapshot(database: Any, source_id: str) -> Tuple[Optional[str], Optional[Any]]:
    """Read the transcript and its identifier from the same revision."""
    from clipflow.dialogue.store import get_transcript, latest_transcript_id

    transcript_id = latest_transcript_id(database.connection, source_id)
    analysis = None if transcript_id is None else get_transcript(database.connection, transcript_id)
    return transcript_id, analysis


_inspection = ContextVar("source_inspection", default=None)


@contextmanager
def inspection_batch(*, shots: bool):
    """Share a single immutable source revision across sequential windows in one request."""
    from clipflow.catalog.cache import source_signature

    signatures = {}

    @functools.lru_cache(maxsize=1)
    def read(video, catalog):
        from clipflow.application.editing.dialogue_timing import spoken_spans
        from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
        from clipflow.catalog import SourceCatalog, fingerprint_source

        signatures.setdefault(video, source_signature(video))
        source_id = fingerprint_source(video)
        with SourceCatalog(Path(catalog)) as database:
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION) if shots else None
            if shots and snapshot is None:
                raise ValueError(f"{Path(video).name} has no analysed shots; call prepare_source first")
            revision, analysis = transcript_snapshot(database, source_id)
        speech = spoken_spans(analysis.model_dump(mode="json")) if shots and analysis is not None else None
        return source_id, snapshot, revision, analysis, speech

    token = _inspection.set(read)
    try:
        yield
        if any(source_signature(path) != signature for path, signature in signatures.items()):
            raise ValueError("Source changed during inspection; inspect it again")
    finally:
        _inspection.reset(token)
        read.cache_clear()


def load_transcript(database: Any, source_id: str) -> Optional[Any]:
    """Return the latest stored ``SpeechAnalysis`` of a source, or ``None``."""
    return transcript_snapshot(database, source_id)[1]


def source_speech(database: Any, source_id: str) -> Optional[List[Tuple[float, float]]]:
    """Return spoken spans of the latest stored transcript (word times, broken segments dropped), or None."""
    from clipflow.application.editing.dialogue_timing import spoken_spans

    # 48de: one segment spanned 34 s of fight with only 3 words; raw segments marked it all as talking.
    analysis = load_transcript(database, source_id)
    return None if analysis is None else spoken_spans(analysis.model_dump(mode="json"))


MUTED_DB = -70.0  # dBFS: a source this quiet has no sound at all, e.g. muted by whoever uploaded it
MUTED_SECONDS = 2.0  # shorter silences are pauses
MUTED_SHARE = 0.3  # a shot with this much of it muted may show talk no one can hear
MUTED_WINDOW = 0.1


@functools.lru_cache(maxsize=8)
def _muted_spans(path: str, stamp: Tuple[int, int]) -> Tuple[Tuple[float, float], ...]:
    import numpy as np

    rate = 8000
    run = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path,
         "-map", "0:a:0", "-vn", "-ac", "1",
         "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True,
    )
    if run.returncode != 0:
        from clipflow.application.sources.inventory import probe_video

        try:
            meta = probe_video(Path(path))
        except (OSError, ValueError, subprocess.SubprocessError):
            return ()
        return () if meta["has_audio"] else ((0.0, meta["duration_seconds"]),)
    samples = np.frombuffer(run.stdout, np.int16).astype(np.float32) / 32768
    step = int(rate * MUTED_WINDOW)
    if len(samples) < step:
        return ()  # Less than one window cannot establish sustained silence.
    windows = samples[: len(samples) // step * step].reshape(-1, step)
    quiet = 20 * np.log10(np.sqrt((windows ** 2).mean(axis=1)) + 1e-12) < MUTED_DB
    spans, begin = [], None
    for k, still in enumerate([*quiet, False]):
        if still and begin is None:
            begin = k
        elif not still and begin is not None:
            if (k - begin) * MUTED_WINDOW >= MUTED_SECONDS:
                spans.append((round(begin * MUTED_WINDOW, 2), round(k * MUTED_WINDOW, 2)))
            begin = None
    return tuple(spans)


def muted_spans(video: PathLike) -> List[Tuple[float, float]]:
    """Return source spans, at least 2 s long, where the video's sound is digital silence.

    Live 2026-12-10: bleach.mp4 went silent from 117 s to its end; its talking shots had no transcript there,
    passed every silent-mouth check and became an edit of mouths talking with no voice.

    :returns: Finite source intervals in seconds, the video duration for a missing audio track,
        or an empty list if no silence could be established.
    """
    try:
        stat = Path(video).stat()
    except OSError:
        return []
    return list(_muted_spans(str(Path(video).resolve()), (stat.st_mtime_ns, stat.st_size)))


def muted_share(start: float, end: float, muted: List[Tuple[float, float]]) -> float:
    """Return the share of ``[start, end)`` that falls in muted spans."""
    if end <= start:
        return 0.0
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in muted) / (end - start)


def muted_text(start: float, end: float, muted: List[Tuple[float, float]]) -> str:
    """Name the muted span that overlaps ``[start, end)`` most, as ``a-b s``."""
    a, b = max(muted, key=lambda s: min(end, s[1]) - max(start, s[0]))
    return f"{a:.1f}-{b:.1f} s"


MUTED_NOTE = "check for visible speech without a voice; silent visuals can be used with music"


def shots_in_range(snapshot: dict, start: float, end: float) -> List[dict]:
    """Return every shot overlapping ``[start, end)`` in source order."""
    return sorted(
        (s for s in snapshot["shots"] if s["candidate"]["source_end"] > start and s["candidate"]["source_start"] < end),
        key=lambda s: s["candidate"]["source_start"],
    )


def overview_shots(found: List[dict], limit: int = LOOK_SHOTS) -> Tuple[List[dict], bool]:
    """Sample the ordered range evenly and indicate whether shots were omitted."""
    if len(found) <= limit:
        return found, False
    step = len(found) / limit
    return [found[int(i * step)] for i in range(limit)], True


def frame_sheets(spans: List[Tuple[str, float, float]]) -> List[bytes]:
    """Return JPEG sheets of the middle frame of each ``(file, start, end)`` span; SCENE n is its index."""
    from clipflow.contracts.media import CandidateSegment
    from clipflow.scenes import create_frame_cards
    from clipflow.scenes.adapters.cards import compose_batch_sheet

    if not spans:
        return []
    cards = create_frame_cards([
        CandidateSegment(asset_id="look", file_path=path, source_start=a, source_end=b) for path, a, b in spans
    ])
    return [compose_batch_sheet(cards[i : i + SHEET_FRAMES]) for i in range(0, len(cards), SHEET_FRAMES)]


def cut_sheets(spans: List[Tuple[str, float, float]]) -> List[bytes]:
    """Return JPEG sheets with the start, middle and end frame of each ``(file, start, end)`` clip; SCENE n is clip n."""
    from clipflow.contracts.media import CandidateSegment
    from clipflow.scenes import create_scene_cards
    from clipflow.scenes.adapters.cards import compose_batch_sheet

    def times(candidate, fps):
        # Live ca0e: one middle frame hid clips that show the subject only partly or only at one end.
        edge = min(1 / fps, (candidate.source_end - candidate.source_start) / 4)
        return (candidate.source_start + edge, (candidate.source_start + candidate.source_end) / 2,
                candidate.source_end - edge)

    if not spans:
        return []
    cards = create_scene_cards([
        CandidateSegment(asset_id="cut", file_path=path, source_start=a, source_end=b) for path, a, b in spans
    ], labels=("START", "MIDDLE", "END"), sample_times=times)
    return [compose_batch_sheet(cards[i : i + CUT_SHEET_CLIPS]) for i in range(0, len(cards), CUT_SHEET_CLIPS)]


def skipped_gaps(found: List[dict], shown: List[dict]) -> List[dict]:
    """Group shots left out of a thinned look into ``{start, end, shots}`` runs between the shown ones."""
    shown_ids = {s["shot_id"] for s in shown}
    gaps: List[dict] = []
    run: List[dict] = []
    for shot in [*found, None]:
        if shot is not None and shot["shot_id"] not in shown_ids:
            run.append(shot)
            continue
        if run:
            gaps.append(dict(start=round(run[0]["candidate"]["source_start"], 2),
                             end=round(run[-1]["candidate"]["source_end"], 2), shots=len(run)))
            run = []
    return gaps


def _motion_samples(shot: dict) -> list:
    """Return stored motion samples without filling gaps."""
    return (shot.get("motion_profile") or {}).get("samples", [])


def _motion_rows(shots: Sequence[dict], start: float, end: float) -> list:
    """Return [source second, motion score] rows in [start, end)."""
    return sorted(
        [round(s["time"], 6), round(s["score"], 4)]
        for shot in shots
        if shot["candidate"]["source_start"] < end and shot["candidate"]["source_end"] > start
        for s in _motion_samples(shot)
        if start <= s["time"] < end
    )


def look_source(video: PathLike, start: float, end: float, *, catalog: PathLike,
                page: Optional[int] = None, include_frames: bool = True) -> Dict[str, Any]:
    """List shots of a source range with time, speech share and motion, plus sheets of their frames.

    :param start: Source second where the range starts; ``end`` is in source seconds too.
    :param page: Show the range's shots page by page, ``LOOK_SHOTS`` each in source order with all three
        frames, instead of the thinned overview; ``pages`` says how many there are.
    :param include_frames: False skips JPEG generation and returns null ``frames`` and empty ``sheets``.
    :returns: ``shots`` (``scene`` is the SCENE number on the sheets), ``thinned``, ``skipped`` (runs a
        thinned look left out), ``page``, ``pages``, ``speech_known``, ``muted`` (source spans with no
        sound at all; their shots carry ``no_sound`` for review), ``frames`` (each shot's middle
        frame when thinned, else its start, middle and end) and ``sheets`` as JPEG bytes.
        Each shot's ``peak_motion_time`` is a source-second hint that may be a fallback
        when ``motion_sample_count`` is zero.
    :raises ValueError: The video is not indexed, the range is empty or the page is outside it.
    """
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog, fingerprint_source

    if not end > start:
        raise ValueError("end must be after start")
    batch = _inspection.get()
    if batch is not None:
        _, snapshot, _, _, speech = batch(video, catalog)
    else:
        source_id = fingerprint_source(video)
        with SourceCatalog(Path(catalog)) as database:
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
            if snapshot is None:
                raise ValueError(f"{Path(video).name} has no analysed shots; call prepare_source first")
            speech = source_speech(database, source_id)
    muted = muted_spans(video)
    # Live 2026-12-09: thinning hid which shots were left out; skipped names them, page shows them.
    found = shots_in_range(snapshot, start, end)
    pages = max(1, math.ceil(len(found) / LOOK_SHOTS))
    if page is not None:
        if type(page) is not int or not 0 <= page < pages:
            raise ValueError(f"page must be 0-{pages - 1} for this range")
        shots, thinned = found[page * LOOK_SHOTS:(page + 1) * LOOK_SHOTS], False
    else:
        shots, thinned = overview_shots(found)
    listed = []
    for index, shot in enumerate(shots):
        c = shot["candidate"]
        silent = muted_share(c["source_start"], c["source_end"], muted)
        listed.append(dict(
            scene=index, shot=shot["shot_id"][:SHOT_ID_CHARS], start=round(c["source_start"], 2),
            end=round(c["source_end"], 2), length=round(c["source_end"] - c["source_start"], 2),
            # With no sound no one is heard talking, so a speech share of 0 would read as a quiet shot.
            speech=source_speech_fraction(c["source_start"], c["source_end"], speech)
            if speech and silent < MUTED_SHARE else None,
            motion=round(c.get("motion_score", 0.5), 2),
            peak_motion_time=c.get("peak_motion_time"),
            motion_sample_count=len(_motion_samples(shot)),
            **({"no_sound": round(silent, 2)} if silent >= MUTED_SHARE else {}),
        ))
    frames, sheets = None, []
    if include_frames:
        spans = [(s["candidate"]["file_path"], s["candidate"]["source_start"], s["candidate"]["source_end"])
                 for s in shots]
        # Zoomed views include edges to reveal captions and other characters before the cut.
        frames = "middle" if thinned else "start, middle, end"
        sheets = frame_sheets(spans) if thinned else cut_sheets(spans)
    return dict(range=[start, end], shots=listed, thinned=thinned,
                skipped=skipped_gaps(found, shots) if thinned else [], page=page, pages=pages,
                speech_known=speech is not None, muted=[[a, b] for a, b in muted if b > start and a < end],
                frames=frames, sheets=sheets)


LOOK_SHOT_FRAMES = (4, 16)
LOOK_SHOT_SECONDS = 30.0  # a longer range belongs to look_source
LOOK_SHOT_SIZES = {"small": dict(column_width=384, columns=4, per_sheet=16),
                   "large": dict(column_width=640, columns=2, per_sheet=4)}


def shot_frame_times(start: float, end: float, frames: int, edge: float = 0.05) -> List[float]:
    """Return ``frames`` evenly spaced times from the first to the last frame of ``[start, end)``.

    :param edge: Seconds kept off ``end``, more than one frame at 24-30 fps, so the last time never
        rounds onto the next shot's first frame.
    """
    first, last = start, max(start, end - edge)
    return [round(first + (last - first) * k / (frames - 1), 3) for k in range(frames)]


def look_shot(video: PathLike, *, catalog: PathLike, shot: Optional[str] = None, start: Optional[float] = None,
              end: Optional[float] = None, frames: int = 8, size: str = "large",
              crop: Optional[Sequence[float]] = None, inspect_repeats: bool = False, inspect_motion: bool = False) -> Dict[str, Any]:
    """Show frames of one shot or source range with their exact times, optionally larger or cropped.

    Live 2026-12-09: trims were guessed from START/MIDDLE/END frames without times, and a character
    flashing 0.3 s before a shot's end never showed.

    :param crop: ``[x0, y0, x1, y1]`` fractions of the frame to keep and enlarge, each side at least 0.1.
    :param inspect_motion: Include source-clock change peaks and estimated distinct picture rate.
    :param inspect_repeats: Compare consecutive full frames over up to 30 source seconds.
    :returns: ``shot`` (its id or None), ``range``, ``frames`` as ``{frame, time}``, ``cuts`` (source times
        where the picture changes at once inside the range, a hint for trims), ``speech`` (share of the range
        where someone talks), ``lines`` spoken in it (find_lines indexes), ``ask`` and ``sheets``.
        ``motion_samples`` gives full-frame [source second, intensity 0–1] rows in time order,
        or an empty list when no measurements fall in the range.
    :raises ValueError: Neither or both of shot and range, an unknown shot, a range over 30 s, or bad
        frames, size or crop.
    """
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.application.steps import resolve_shot_ids
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.scenes import create_timed_frame_sheets, find_inner_cuts

    if (shot is None) == (start is None or end is None):
        raise ValueError("give either shot or start and end")
    if type(frames) is not int or not LOOK_SHOT_FRAMES[0] <= frames <= LOOK_SHOT_FRAMES[1]:
        raise ValueError(f"frames must be a whole number from {LOOK_SHOT_FRAMES[0]} to {LOOK_SHOT_FRAMES[1]}")
    if size not in LOOK_SHOT_SIZES:
        raise ValueError(f"size must be one of {', '.join(LOOK_SHOT_SIZES)}")
    if crop is not None and (
            len(crop) != 4 or any(type(v) not in (int, float) for v in crop)
            or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1)
            or crop[2] - crop[0] < 0.1 or crop[3] - crop[1] < 0.1):
        raise ValueError("crop must be [x0, y0, x1, y1] fractions from 0 to 1, each side at least 0.1")
    batch = _inspection.get()
    if batch is not None:
        _, snapshot, _, analysis, speech = batch(video, catalog)
    else:
        with SourceCatalog(Path(catalog)) as database:
            source_id = fingerprint_source(video)
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
            speech, analysis = source_speech(database, source_id), load_transcript(database, source_id)
    if snapshot is None:
        raise ValueError(f"{Path(video).name} has no analysed shots; call prepare_source first")
    if shot is not None:
        found = resolve_shot_ids(snapshot, [shot])[0]
        sid, path = found["shot_id"], found["candidate"]["file_path"]
        start, end = found["candidate"]["source_start"], found["candidate"]["source_end"]
    else:
        sid, path = None, str(video)
        start, end = float(start), float(end)
        if not 0 <= start < end or end - start > LOOK_SHOT_SECONDS:
            raise ValueError(f"start and end must be an increasing range of at most {LOOK_SHOT_SECONDS:g} s")
    times = shot_frame_times(start, end, frames)
    extra = {}
    if inspect_motion:
        from clipflow.application.editing.motion import inspect_motion_window

        extra["motion"] = inspect_motion_window(path, start, end, include_repeats=inspect_repeats)
        if inspect_repeats:
            extra["repeated_frames"] = extra["motion"].pop("repeated_frames")
    elif inspect_repeats:
        from clipflow.scenes import inspect_repeated_frames

        extra["repeated_frames"] = inspect_repeated_frames(path, start, end)
    from clipflow.application.editing.picture_review import sample_review

    stats = []
    sheets = create_timed_frame_sheets(path, times, crop=list(crop) if crop else None,
                                       sample_stats=stats, **LOOK_SHOT_SIZES[size])
    if not crop:
        extra.update(sample_review(stats, times))
    # Live 2026-12-09: on a fast AMV one detected shot held three pictures; the agent trimmed by guess.
    cuts = find_inner_cuts(path, start, end)
    # Live 2026-12-10: talking shots were picked with no line and stayed silent mouths; show it while choosing.
    spoken = [dict(line=n, text=s.text.strip()) for n, s in enumerate(analysis.segments if analysis else [])
              if s.text.strip() and s.end > start and s.start < end]
    muted = muted_spans(video)
    silent = muted_share(start, end, muted)
    review = extra.setdefault("picture_review", {})
    review["focus"] = (
        "What should the viewer follow? If only that subject needs separation, consider segment_mask "
        "with an add_adjustment grade after timing. Leave clear shots alone."
    )
    if cuts:
        review["timing"] = "Verify and split internal cuts before slowing any action."
    elif not spoken:
        review["timing"] = (
            "If the gesture is too brief, inspect_motion or shot_cues can locate it. "
            "Compare try_cut retiming with interpolation=rife only on continuous motion."
        )
    return dict(shot=sid[:SHOT_ID_CHARS] if sid else None, range=[round(start, 3), round(end, 3)],
                frames=[dict(frame=k, time=t) for k, t in enumerate(times)], cuts=cuts,
                motion_samples=_motion_rows([found] if shot is not None else snapshot["shots"], start, end),
                speech=round(source_speech_fraction(start, end, speech), 2) if speech and silent < MUTED_SHARE
                else None, lines=spoken,
                ask=f"no sound here ({muted_text(start, end, muted)}): {MUTED_NOTE}" if silent >= MUTED_SHARE
                else LOOK_SHOT_ASK, sheets=sheets, **extra)


def manual_audio(video, selections):
    """Provide source bounds without requiring transcript generation for manual excerpts."""
    from clipflow.application.sources.inventory import probe_video
    from clipflow.contracts.speech import SpeechAnalysis

    if not selections or not all(isinstance(row, dict) and "source" in row for row in selections):
        raise ValueError(f"{Path(video).name} has no transcript; use source bounds or call prepare_source first")
    return SpeechAnalysis(file_path=str(video), duration=probe_video(Path(video))["duration_seconds"], segments=[])


def find_lines(video: PathLike, start: float, end: float, *, catalog: PathLike,
               include_details: bool = False, selections: Optional[List[dict]] = None,
               search=None, inspect_audio: bool = False) -> Dict[str, Any]:
    """List transcript lines of a source range: index, spoken time, text and whether its timing is reliable.

    :param selections: Optional exact excerpts to measure independently of a cut.
    :param search: Optional filters and ranking applied before returning word evidence.
    :param inspect_audio: Measure speech activity and word levels for short selections.
    :raises ValueError: The range is empty or a transcript selection cannot be resolved.
    """
    from clipflow.application.editing.voice_selection import measure
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.dialogue.retrieval.cleaning import unreliable_segments

    if not end > start:
        raise ValueError("end must be after start")
    batch = _inspection.get()
    if batch is not None:
        source_id, _, revision, analysis, _ = batch(video, catalog)
    else:
        with SourceCatalog(Path(catalog)) as database:
            source_id = fingerprint_source(video)
            revision, analysis = transcript_snapshot(database, source_id)
    if analysis is None:
        analysis = manual_audio(video, selections)
    broken = unreliable_segments(analysis)
    lines = []
    for index, segment in enumerate(analysis.segments):
        a = segment.words[0].start if segment.words else segment.start
        b = segment.words[-1].end if segment.words else segment.end
        if b > start and a < end and segment.text.strip():
            lines.append(dict(line=index, start=round(a, 2), end=round(b, 2), text=segment.text.strip(),
                              reliable=index not in broken))
    result = dict(range=[start, end], lines=lines)
    speakers = None
    if search is not None:
        from clipflow.application.editing.line_search import rank_lines

        speakers = rank_lines(result, search, analysis, revision, source_id, catalog, LINE_TAIL_SECONDS, NEXT_WORD_GAP)
        lines = result["lines"]
    if selections is not None:
        result.update(transcript_id=revision, selections=measure(analysis, selections, LINE_TAIL_SECONDS, NEXT_WORD_GAP))
    if inspect_audio:
        from clipflow.dialogue.delivery import inspect_delivery

        reports = inspect_delivery(Path(video), analysis, selections or [], result.get("selections", []))
        if fingerprint_source(video) != source_id:
            raise ValueError("Source changed during audio inspection")
        for span, report in zip(result["selections"], reports):
            span["delivery"] = report
    if include_details:
        result["transcript_id"] = revision
        singles = [dict(segments=[row["line"]]) for row in lines]
        for row, span in zip(lines, measure(analysis, singles, LINE_TAIL_SECONDS, NEXT_WORD_GAP)):
            index = row["line"]
            row["words"] = [dict(index=i, word=w.word, start=w.start, end=w.end)
                            for i, w in enumerate(analysis.segments[index].words)]
            if speakers is not None:
                for word, assignment in zip(row["words"], speakers.segments[index].words):
                    word.update(speaker_ids=assignment.speaker_ids, speaker_status=assignment.status,
                                speaker_coverage=assignment.coverage)
            row.update(
                timing_basis="words" if analysis.segments[index].words else "segment",
                unreliable_reason=broken.get(index),
                single_line={key: round(span[key], 6) for key in ("source_start", "source_end", "duration")},
            )
    return result


def line_spans(analysis: Any, lines: List[dict]) -> List[dict]:
    """Resolve padded source spans with either a clip index or a start in original song seconds.

    :raises ValueError: A malformed line, an unknown segment or a span the phrase policy refuses.
    """
    from clipflow.application.editing.voice_selection import resolve

    return resolve(analysis, lines, LINE_TAIL_SECONDS, NEXT_WORD_GAP)


SYNC_TOLERANCE = 0.15  # seconds a mouth may drift from its voice before it reads as out of sync


def sync_clip(clip: dict, line: dict, shot: Tuple[float, float]) -> Tuple[dict, float]:
    """Shift a clip inside its own shot so the line's mouth matches its voice.

    :returns: The shifted clip and how many seconds it still misses the line's start.
    """
    length = clip["source_end"] - clip["source_start"]
    start = max(shot[0], min(line["source_start"], shot[1] - 1 / 30 - length))
    return dict(clip, source_start=start, source_end=start + length), abs(start - line["source_start"])


def requires_normal_speed(clip: dict, voice: dict) -> bool:
    """Return whether a placed voice overlaps its own source footage."""
    source_overlap = (
        clip["source_end"] > voice["source_start"]
        and clip["source_start"] < voice["source_end"]
    )

    return source_overlap and voice_overlap(clip, voice) > 0.0


def in_sync(clip: dict, voice: dict) -> bool:
    """Tell whether a clip shows the voice's own source moment at the time the voice plays it."""
    overlaps = clip["source_end"] > voice["source_start"] and clip["source_start"] < voice["source_end"]
    drift = (clip["timeline_start"] - voice["at"]) - (clip["source_start"] - voice["source_start"])
    return overlaps and abs(drift) <= SYNC_TOLERANCE


def cut_problems(clips: List[dict], speech: Optional[List[Tuple[float, float]]],
                 voices: List[dict] = (), spoken: List[Tuple[int, float, float]] = ()) -> List[str]:
    """Name what is wrong with a timed cut, in words the agent can act on.

    :param voices: Placed lines with ``at`` (timeline second), ``duration`` and their source span.
    :param spoken: ``(line, start, end)`` of the source's transcript lines in source seconds, as find_lines numbers them.
    """
    return cut_findings(clips, speech, voices, spoken)[0]


def cut_findings(clips: List[dict], speech: Optional[List[Tuple[float, float]]],
                 voices: List[dict] = (), spoken: List[Tuple[int, float, float]] = ()) -> Tuple[List[str], List[dict]]:
    """Return problems and candidate source lines in clip order."""
    problems, offers = [], []
    end = max((c.get("timeline_end", 0.0) for c in clips), default=0.0)
    ordered = sorted(voices, key=lambda v: v["at"])
    for v in ordered:
        if v["at"] + v["duration"] > end + 0.01:
            problems.append(f"line {v['line']} ends {v['at'] + v['duration'] - end:.1f} s after the edit; "
                            "start it at an earlier clip or drop it")
    for a, b in zip(ordered, ordered[1:]):
        if a["at"] + a["duration"] > b["at"] + 0.01:
            problems.append(f"line {b['line']} starts {a['at'] + a['duration'] - b['at']:.1f} s before line "
                            f"{a['line']} ends; move one of them")
    for i, clip in enumerate(clips):
        if clip.get("speed", 1.0) != 1.0:
            locked = next(
                (
                    v for v in voices
                    if requires_normal_speed(clip, v)
                ),
                None,
            )

            if locked is not None:
                problems.append(
                    f"clip {i} plays its own line {locked['line']} "
                    f"at {clip['speed']:g}x; use 1.0x to preserve lip sync"
                )
                continue

        synced = [v for v in voices if in_sync(clip, v)]
        exempt = [(v["source_start"], v["source_end"]) for v in synced]
        share = source_speech_fraction(clip["source_start"], clip["source_end"], speech or [], exempt=exempt)
        length = clip["source_end"] - clip["source_start"]
        own = [v for v in voices if clip["source_end"] > v["source_start"]
               and clip["source_start"] < v["source_end"] and v not in synced]
        under = [v for v in voices if v["at"] < clip["timeline_end"]
                 and clip["timeline_start"] < v["at"] + v["duration"]]
        if share >= MOSTLY_SPEECH and own:
            problems.append(f"clip {i} is line {own[0]['line']}'s own shot but its mouth is off the voice; "
                            f"start line {own[0]['line']} at this clip or use another shot")
            continue
        if share >= MOSTLY_SPEECH and under:
            problems.append(f"clip {i} shows another mouth talking ({share:.0%}) under line "
                            f"{under[0]['line']}; pick a quiet shot")
            continue
        # Talk the edit plays no voice over: a line heard over part of the clip covers only that part.
        rate = clip.get("speed", 1.0)
        heard = [((max(v["at"], clip["timeline_start"]) - clip["timeline_start"]) * rate + clip["source_start"],
                  (min(v["at"] + v["duration"], clip["timeline_end"]) - clip["timeline_start"]) * rate
                  + clip["source_start"])
                 for v in under]
        silent = source_speech_fraction(clip["source_start"], clip["source_end"], speech or [], exempt=exempt + heard)
        if silent >= SILENT_MOUTH_SHARE and silent * length >= SILENT_MOUTH_SECONDS:
            share = silent
            said = [n for n, a, b in spoken if b > clip["source_start"] and a < clip["source_end"]]
            # Live 1947: clear close-ups talk; "pick a quieter shot" left 13 silent mouths and 2 lines in a song.
            # Live 2026-12-10: as a note it was skipped, and the agent dropped lines to clear other problems,
            # leaving four of eight clips talking with no voice; a problem with three ways out and a keep.
            quiet = quiet_part(clip["source_start"], clip["source_end"], speech or [], exempt)
            ways = []
            if said:
                offer = dict(segments=[said[0], said[-1]], at_clip=i)
                offers.append(offer)
                ways.append(f"give it its line ({json.dumps(offer)})")
            ways += [f"trim it to its quiet part ({quiet[0]:.2f}-{quiet[1]:.2f} s)"] if quiet else []
            ways += ["pick another shot"]
            problems.append(f"clip {i} talks in the source ({share:.0%}) and is silent here: "
                            + (", ".join(ways[:-1]) + ", or " if len(ways) > 1 else "") + ways[-1]
                            + "; verify visible speech in motion with check_cut")
            continue
        # Live 2026-12-10: "Bye-bye now" started 0.6 s early over a night shot whose mouth was open mid-word; the
        # clip as a whole talked too little to count, so check the part the voice plays over.
        for v, (source_a, source_b) in zip(under, heard):
            if v in synced:
                continue
            a, b = max(v["at"], clip["timeline_start"]), min(v["at"] + v["duration"], clip["timeline_end"])
            if b <= a:
                continue
            part = source_speech_fraction(source_a, source_b, speech or [], exempt=exempt)
            if part >= MOSTLY_SPEECH:
                problems.append(f"clip {i} shows another mouth talking ({part:.0%}) while line {v['line']} plays "
                                f"over it ({a:.1f}-{b:.1f} s); pick a quiet shot or move the line")
                break
    return problems, offers


EDGE_SECONDS = 0.25  # a cut this close to a clip's edge leaves a few frames of another shot: a flicker
EDGE_MARGIN = 0.1  # OpenCV times can trail the render's seek by a frame or two; slide past them


def clear_edges(clip: dict, shot: Optional[Tuple[float, float]], k: int, synced: List[dict]
                ) -> Tuple[dict, Optional[str]]:
    """Slide a clip inside its shot off a picture cut near its start or end, keeping its length.

    :param shot: The kept source range the clip may move in.
    :param synced: Lines in sync with this clip; a slide that would lose their sync is not made.
    :returns: The slid clip with what was done; the same clip with a note when it cannot move; or the same
        clip with ``None`` when no edge shows another shot.
    """
    from clipflow.scenes import find_inner_cuts

    a, b = clip["source_start"], clip["source_end"]
    try:
        tail = [c for c in find_inner_cuts(clip["asset_path"], max(a, b - 2 * EDGE_SECONDS), b + 0.01, edge=0)
                if c > b - EDGE_SECONDS]
        head = [c for c in find_inner_cuts(clip["asset_path"], a, min(b, a + 2 * EDGE_SECONDS), edge=0)
                if c < a + EDGE_SECONDS]
    except ValueError:
        return clip, None
    # Live 2026-12-10: clips ended on 1-2 frames of the next shot, a flicker at two cuts of a good edit.
    shift = -(b - tail[0] + EDGE_MARGIN) if tail else (head[-1] - a + EDGE_MARGIN) if head else 0.0
    if not shift:
        return clip, None
    side = "end" if tail else "start"
    moved = dict(clip, source_start=a + shift, source_end=b + shift)
    room = shot is not None and shot[0] - 0.05 <= a + shift and b + shift <= shot[1] + 0.05
    if room and all(in_sync(moved, v) for v in synced):
        return moved, (f"clip {k} slid {abs(shift):.2f} s {'earlier' if shift < 0 else 'later'} in its shot to leave "
                       f"out another shot's frames at its {side}")
    at = tail[0] if tail else head[-1]
    return clip, (f"clip {k} shows another shot's frames at its {side} (a cut at {at:.2f} s): a flicker; trim it "
                  "to stay inside one picture or pick another part of the shot")


LINE_TAIL_SECONDS = 0.5  # a line may ring on this long after its last word, over the next clip if need be
NEXT_WORD_GAP = 0.05  # and stops this long before the next spoken word


SILENT_MOUTH_SHARE = 0.4  # a clip talking this much of its length reads as a mouth moving with no voice
SILENT_MOUTH_SECONDS = 0.5  # less talk than this is a breath or noise, not a sentence


def quiet_part(start: float, end: float, speech: List[Tuple[float, float]],
               exempt: List[Tuple[float, float]] = ()) -> Optional[Tuple[float, float]]:
    """Return the longest stretch of ``[start, end)`` with no speech, at least 0.5 s, or ``None``."""
    talk = sorted((max(a, start), min(b, end)) for a, b in speech if b > start and a < end
                  and not any(x <= a and b <= y for x, y in exempt))
    best, at = None, start
    for a, b in [*talk, (end, end)]:
        if a - at >= SILENT_MOUTH_SECONDS and (best is None or a - at > best[1] - best[0]):
            best = (at, a)
        at = max(at, b)
    return best


def order_notes(clips: List[dict]) -> List[str]:
    """Name clips that go back in the source, so the agent can check the story does not contradict itself."""
    # Live 2026-12-09: a hard order made the agent take longer shots with captions at their edges.
    return [f"clip {i} goes back {clips[i - 1]['source_start'] - c['source_start']:.1f} s in the source; "
            "make sure it does not contradict what the viewer already saw"
            for i, c in enumerate(clips) if i and c["source_start"] < clips[i - 1]["source_start"]]


def place_lines(clips: List[dict], lines: List[dict], shot_of: List[Optional[Tuple[float, float]]]
                ) -> Tuple[List[dict], List[dict], List[str]]:
    """Sync clip-bound lines to their shots and place independent voices at their song times.

    :raises ValueError: An explicit song time falls outside the timed clips.

    :param shot_of: Source range of each clip's shot, or ``None`` when unknown.
    :returns: The clips, the placed voices and problems found while placing.
    """
    clips, voices, problems = [dict(c) for c in clips], [], []
    for line in lines:
        if "relative_clip" in line:
            k = line["relative_clip"]
            if not 0 <= k < len(clips):
                raise ValueError(f"line {line['line']}: unknown at_clip {k}")
            line = dict(line, at_music=clips[k]["timeline_start"] + line["offset"])
        if "at_music" in line:
            at = line["at_music"]
            if "word_sync" in line:
                origin, stop = clips[0]["timeline_start"], clips[-1]["timeline_end"]
                if at < origin - 1e-9 or at + line["duration"] > stop + 1e-9:
                    raise ValueError(f"line {line['line']}: word_sync would trim the selection. "
                                     "Change the target, padding or word_range.")
                at = max(origin, at)
                sync = line["word_sync"]
                # Match the mixer's millisecond delay without changing the requested picture timing.
                predicted = origin + round((at - origin) * 1000) / 1000 + sync["source_time"] - line["source_start"]
                line = dict(line, at_music=at, word_sync=dict(
                    sync, predicted_song_time=round(predicted, 9),
                    delay_error_ms=round((predicted - sync["at_music"]) * 1000, 6)))
            # The covering clip provides review context only. It never drives this voice's timing.
            index = next((i for i, c in enumerate(clips) if c["timeline_start"] <= at < c["timeline_end"]), None)
            if index is None:
                raise ValueError(f"line {line['line']}: at_music {at} falls outside the timed clips")
            voices.append(dict(line, at=at, at_clip=index))
            continue
        k = line["at_clip"]
        if not 0 <= k < len(clips):
            problems.append(f"line {line['line']}: at_clip {k} is not in this cut of {len(clips)} clips")
            continue
        shot = shot_of[k]
        at = clips[k]["timeline_start"]
        if shot and shot[0] < line["source_end"] and line["source_start"] < shot[1]:
            clips[k], _ = sync_clip(clips[k], line, shot)
            # Live ca0e: a line late in its shot could not start at the clip's start, and "give it a longer
            # piece" made it worse (0.5 -> 3.2 s off), so the agent dropped lines. The voice starts inside the clip;
            # a line begun in the shot before leads in under the previous clip (a J-cut), never before the cut.
            at = max(clips[0]["timeline_start"], at + line["source_start"] - clips[k]["source_start"])
        voices.append(dict(line, at=at))
    return clips, voices, problems


LOOK_SONG_ZOOM_SECONDS = 30.0  # a zoom lists every beat; a longer range reads as noise
STRONG_HIT = 7  # off-beat hits at least this strong (0-9) are listed
ON_BEAT_SECONDS = 0.05  # an onset this close to a beat is that beat


def song_hits(music, start: float, end: float) -> Dict[str, Any]:
    """List beats and strong off-beat hits of a song range with a 0-9 strength ranked within the song.

    Raw accents sit in a narrow band (0.11-0.29 on the test song), so a rank reads better than the number.

    :param music: The song's ``MusicAnalysis``; times are song seconds, as ``music_start``.
    :returns: ``range``, ``bpm``, ``beats`` and ``hits`` as ``{time, strength}`` in time order.
    """
    from bisect import bisect_left

    accent: Dict[float, float] = {}
    for event in [*music.beats, *music.onsets]:
        accent[event.time] = max(accent.get(event.time, 0.0), event.accent_score)
    ranked = sorted(accent.values())
    beat_times = sorted({b.time for b in music.beats})

    def strength(time):
        return min(9, bisect_left(ranked, accent[time]) * 10 // len(ranked))

    def on_beat(time):
        k = bisect_left(beat_times, time)
        return any(abs(beat_times[j] - time) <= ON_BEAT_SECONDS for j in (k - 1, k) if 0 <= j < len(beat_times))

    beats = [dict(time=round(t, 2), strength=strength(t)) for t in beat_times if start <= t < end]
    hits = [dict(time=round(t, 2), strength=strength(t)) for t in sorted({o.time for o in music.onsets})
            if start <= t < end and not on_beat(t) and strength(t) >= STRONG_HIT]
    return dict(range=[start, end], bpm=round(music.bpm, 1), beats=beats, hits=hits)


def _activity_data(activity, audio_sha256: str) -> dict:
    """Preserve full measurement bounds and flag unavailable bass before caching."""
    bass = "bass_unavailable" not in activity.reason.split(",")
    return dict(audio_sha256=audio_sha256, reason=activity.reason, gaps=activity.unreliable_ranges,
                tempo_checked=True,
                samples=[[s.start, s.end, s.energy_db, s.bass_db if bass else None, s.onset_count]
                         for s in activity.samples])


def activity_window(data: dict, start: float, end: float) -> dict:
    """Return whole original-grid intervals overlapping the requested song range.

    :returns: Energy changes relative to the preceding interval, even outside the range.
    """
    rows = []
    previous = None
    for a, b, energy, bass, count in data["samples"]:
        if a >= end:
            break
        if b > start:
            delta = None if previous is None else round(energy - previous, 2)
            rows.append([round(a, 5), round(b, 5), round(energy, 2), delta,
                         None if bass is None else round(bass, 2), count, round(count / (b - a), 2)])
        previous = energy
    return dict(track_reason=data["reason"],
                beat_gaps=[[a, b] for a, b in data["gaps"] if a < end and b > start],
                columns=["start", "end", "energy_db", "delta_db", "bass_db", "onset_count", "onsets_per_s"],
                intervals=rows)


def _song_activity(audio: PathLike, directory: Path, start: float, end: float, bpm: float) -> dict:
    """Reuse measured activity or fill a missing or outdated cache on the first range request."""
    from clipflow.application.editing.timing import analyze_music_with_activity
    from clipflow.catalog import fingerprint_source
    from clipflow.music.constants import FALLBACK_BPM

    path = directory / "activity-v1.json"
    digest = fingerprint_source(audio)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Legacy activity cannot distinguish a measured tempo equal to the fallback.
        if data["audio_sha256"] == digest and (bpm != FALLBACK_BPM or data.get("tempo_checked")):
            return activity_window(data, start, end)
    except (FileNotFoundError, ValueError, TypeError, KeyError, ZeroDivisionError):
        pass
    data = _activity_data(analyze_music_with_activity(str(audio), target_window=15).activity, digest)
    write_json_atomic(path, data)
    return activity_window(data, start, end)


def song_events(music, start: float, end: float) -> Dict[str, Any]:
    """Select all events in the half-open song interval before rounding for display."""

    def rows(points):
        return [[round(p.time, 5), round(p.strength, 3), round(p.accent_score, 3)]
                for p in points if start <= p.time < end]

    return dict(range=[start, end], bpm=round(music.bpm, 3),
                columns=["time", "onset_strength", "accent_score"],
                beats=rows(music.beats), onsets=rows(music.onsets))


def look_song(audio: PathLike, directory: PathLike, start: Optional[float] = None,
              end: Optional[float] = None) -> Dict[str, Any]:
    """Describe a song for planning chapters: length, tempo, 5 s energy levels and beat-snapped chapter edges.

    The first call writes ``music.json`` and ``song.json`` into ``directory``; later calls and try_cut reuse them.
    With both bounds it returns beat and onset rows plus overlapping activity intervals in song seconds.

    :returns: For a whole song, ``duration``, ``bpm``, ``energy`` (``level`` 0-9 per window), ``chapters`` (``music_start`` and
        ``duration`` that meet end to end) and the ``music`` path.
    :raises ValueError: Only one of start and end, or a zoom range over 30 s or outside the song.
    """
    from clipflow.application.editing.map_outline import _snap, chapter_count, energy_profile
    from clipflow.application.editing.timing import analyze_music_with_activity
    from clipflow.application.steps import MUSIC_FORMAT, load_music
    from clipflow.catalog import fingerprint_source

    directory = Path(directory)
    if (start is None) != (end is None):
        raise ValueError("give both start and end to zoom in, or neither for the whole song")
    summary = directory / "song.json"
    cached = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else None
    if start is not None:
        whole = cached if cached is not None else look_song(audio, directory)
        start, end = float(start), float(end)
        if not 0 <= start < end <= whole["duration"] + 0.05 or end - start > LOOK_SONG_ZOOM_SECONDS:
            raise ValueError(f"start and end must be an increasing range of at most {LOOK_SONG_ZOOM_SECONDS:g} s "
                             f"inside the {whole['duration']:g} s song")
        music = load_music(whole["music"], audio)
        return dict(song_events(music, start, end), activity=_song_activity(audio, directory, start, end, music.bpm))
    music_path = directory / "music.json"
    if cached is not None:
        # Older summaries treated an empty gap list as evidence of a pulse, even with 0–1 beats.
        if any(row.get("beats") for row in cached.get("energy", [])):
            try:
                beats = json.loads(music_path.read_text(encoding="utf-8"))["music"]["beats"]
            except (OSError, ValueError, KeyError, TypeError):
                # A summary can still be inspected. Range requests validate the full analysis.
                return cached
            if isinstance(beats, list) and len(beats) < 2:
                for row in cached["energy"]:
                    row["beats"] = False
        return cached
    directory.mkdir(parents=True, exist_ok=True)
    analysis = analyze_music_with_activity(str(audio), target_window=15)
    music = analysis.music
    digest = fingerprint_source(audio)
    write_json_atomic(music_path, dict(format=MUSIC_FORMAT, kind="music", audio_sha256=digest,
                                       music=music.model_dump(mode="json")))
    write_json_atomic(directory / "activity-v1.json", _activity_data(analysis.activity, digest))
    count = chapter_count(music.duration)
    beats = [b.time for b in music.beats]
    song_end = math.floor(music.duration * 1000) / 1000
    edges = [0.0] + [round(_snap(music.duration * i / count, beats), 3) for i in range(1, count)] + [song_end]
    result = dict(
        duration=round(music.duration, 2), bpm=round(music.bpm, 1),
        energy=energy_profile(analysis.activity, music.duration),
        chapters=[dict(music_start=a, duration=round(b - a, 3)) for a, b in zip(edges, edges[1:])],
        music=str(music_path),
    )
    write_json_atomic(summary, result)
    return result


def plan_problems(chapters: List[dict], song_end: float, snapshot: dict, why: str = "") -> List[str]:
    """Check a plan's frame: chapters meet end to end and their source holds enough footage.

    :param chapters: ``{music_start, duration, source: [start, end], flashback?}`` in song order.
    :param song_end: Last song second, as look_song's chapters give it.
    :param why: Why the plan covers only part of the song; required for such a window.
    """
    problems = []
    start = edge = chapters[0]["music_start"] if chapters else 0.0
    for k, ch in enumerate(chapters):
        a, b = ch["source"]
        if abs(ch["music_start"] - edge) > 0.05:
            problems.append(f"chapter {k} starts at {ch['music_start']:.2f} s; the previous one ends at {edge:.2f} s")
        edge = ch["music_start"] + ch["duration"]
        if any("speed" in moment for moment in ch.get("moments", [])):
            # Only moment_findings can measure the playback length of a retimed selection.
            continue
        footage = sum(min(s["candidate"]["source_end"], b) - max(s["candidate"]["source_start"], a)
                      for s in shots_in_range(snapshot, a, b))
        if footage < ch["duration"]:
            problems.append(f"chapter {k}: source {a:.0f}-{b:.0f} holds {footage:.1f} s of footage for "
                            f"{ch['duration']:.1f} s of music; widen it")
    if edge > song_end + 0.05:
        problems.append(f"chapters end at {edge:.2f} s; the song lasts {song_end:.2f} s")
    elif (start > 0.05 or song_end - edge > 0.05) and not why.strip():
        problems.append(f"the plan covers {start:.2f}-{edge:.2f} s of the {song_end:.2f} s song; "
                        "say in why why this window, or plan the whole song")
    return problems


def plan_notes(chapters: List[dict]) -> List[str]:
    """Name chapters that start before the previous one in the source and are not marked flashback."""
    return [f"chapter {k} starts before chapter {k - 1} in the source; make sure it does not undo what the viewer "
            "already saw, or mark flashback: true if the brief wants one"
            for k, ch in enumerate(chapters)
            if k and ch["source"][0] < chapters[k - 1]["source"][0] and not ch.get("flashback")]


def off_plan(clips: List[dict], source: Sequence[float]) -> List[str]:
    """Name clips outside their chapter's planned source range."""
    a, b = source
    return [f"clip {i} (source {c['source_start']:.1f}) is outside this chapter's planned range {a:.0f}-{b:.0f}; "
            "follow the plan or change it with plan_song"
            for i, c in enumerate(clips) if c["source_start"] < a - 0.05 or c["source_end"] > b + 0.05]


def plan_song(video: PathLike, chapters: List[dict], *, catalog: PathLike, song: Dict[str, Any], brief: str,
              why: str = "", looked: Optional[dict] = None, saved: Optional[List[dict]] = None,
              hits: Optional[List[List[dict]]] = None) -> Dict[str, Any]:
    """Check the agent's plan, built from moments it saw, against the song's chapters and the source's footage.

    Live 2026-12-10: needs written before looking became "close-up, face" over a back and a white flash;
    a plan is now made of shots the agent looked at, with what it saw in them.

    :param song: look_song's result for the song.
    :param brief: What the whole edit is about.
    :param why: Why the plan covers only part of the song.
    :param looked: ``{"shots": [id prefixes], "ranges": [[start, end]]}`` the agent opened with look_shot;
        ``None`` skips that check.
    :param saved: The chapters of the plan saved before; a chapter given ``add`` appends to its moments.
    :param hits: Strong beats and hits (``{time, strength}``) of each chapter's window, in chapter order.
    :returns: ``status`` ("ok", "draft" while moments are missing, or "problems"), ``problems``, ``todo``,
        ``notes`` (hints; they do not block), ``brief``, ``why`` and the normalized ``chapters``, whose
        ``needs`` are their moments' roles; the last one has ``final`` true.
    """
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog, fingerprint_source

    with SourceCatalog(Path(catalog)) as database:
        snapshot = database.get_source_analysis(fingerprint_source(video), SOURCE_ANALYSIS_VERSION)
    if snapshot is None:
        raise ValueError(f"{Path(video).name} has no analysed shots; call prepare_source first")
    planned, problems, todo, notes = [], [], [], []
    for k, c in enumerate(chapters):
        before = next((s for s in saved or [] if abs(s["music_start"] - float(c["music_start"])) <= 0.05), {})
        raw = c["moments"] if "moments" in c else before.get("moments", [])
        minimum = c.get("min_hold", before.get("min_hold") if "moments" not in c else None)
        moments = [normalize_moment(m) for m in [*raw, *(c.get("add") or [])] if isinstance(m, dict)]
        if c.get("needs") and not moments:
            problems.append(f"chapter {k}: needs written before looking are not taken; look_shot shots and give "
                            'each as a moment: {"shot", "saw", "role"}')
        planned.append(dict(music_start=float(c["music_start"]), duration=float(c["duration"]),
                            source=[float(c["source"][0]), float(c["source"][1])],
                            story=str(c.get("story") or before.get("story") or "").strip(), moments=moments,
                            needs=[m["role"] for m in moments], flashback=bool(c.get("flashback", False)),
                            **({"min_hold": cut_min_hold(minimum)} if minimum is not None else {}),
                            **({"jump": str(c["jump"]).strip()} if str(c.get("jump") or "").strip() else {})))
    if planned:
        planned[-1]["final"] = True  # its last moment is how the edit ends
    last = song["chapters"][-1]
    problems += plan_problems(planned, last["music_start"] + last["duration"], snapshot, why)
    with SourceCatalog(Path(catalog)) as database:
        speech = source_speech(database, fingerprint_source(video))
    muted = muted_spans(video)
    for k, chapter in enumerate(planned):
        for j, m in enumerate(chapter["moments"]):
            found = next((s for s in snapshot.get("shots", []) if m["shot"] and s["shot_id"].startswith(m["shot"])),
                         None)
            if found is not None:
                a, b = m.get("trim") or (found["candidate"]["source_start"], found["candidate"]["source_end"])
                if muted_share(a, b, muted) >= MUTED_SHARE:
                    notes.append(f"chapter {k} moment {j}: shot {m['shot']} overlaps a part with "
                                 f"no sound ({muted_text(a, b, muted)}); {MUTED_NOTE}")
        found, wanted, hints = moment_findings(k, chapter, snapshot, looked, (hits or [])[k] if hits and k < len(hits)
                                               else [])
        problems += found
        todo += wanted
        notes += hints + story_notes(k, chapter, snapshot, speech)
    status = "problems" if problems else "draft" if todo else "ok"
    return dict(status=status, problems=problems, todo=todo, notes=plan_notes(planned) + notes,
                brief=brief.strip(), why=why.strip(), chapters=planned)


LOOK_SHOT_ASK = ("to plan this shot, add it to plan_song as a moment: saw = who is in frame, close/medium/wide, "
                 "a face or a back, in the first and the last frame; role = what it does in the story")
PLAN_HIT_STRENGTH = 8  # a beat or hit this strong (0-9) is worth a moment that lands on it
HIT_SECONDS = 0.3  # a moment's hit this close to a song hit lands on it
LISTED_HITS = 6


SAME_FRAMING_SHARE = 0.8  # this share of moments with one framing reads as one shot repeated


def story_notes(k: int, chapter: dict, snapshot: dict, speech: Optional[List[Tuple[float, float]]]) -> List[str]:
    """Flag speech, repeated framing and unexplained changes in source order for editorial review."""
    notes, framings = [], []
    previous_start = None
    for j, m in enumerate(chapter["moments"]):
        found = next((s for s in snapshot.get("shots", []) if m["shot"] and s["shot_id"].startswith(m["shot"])), None)
        if found is None:
            continue
        a, b = m.get("trim") or (found["candidate"]["source_start"], found["candidate"]["source_end"])
        if previous_start is not None and a < previous_start and not m.get("jump") and not chapter.get("flashback"):
            notes.append(f"chapter {k} moment {j}: source order goes back from {previous_start:g} to {a:g} s")
        previous_start = a
        framings.append(m["saw"].split(":")[0].split()[0].lower() if m["saw"].split() else "")
        share = source_speech_fraction(a, b, speech) if speech else 0.0
        if share >= MOSTLY_SPEECH and "line" not in m:
            notes.append(f"chapter {k} moment {j}: someone talks in this shot ({share:.0%}) and it has no line; "
                         "give it its line, or check on its frames that no mouth moves")
    top = max(set(framings), key=framings.count) if framings else ""
    if len(framings) >= 4 and top and framings.count(top) >= SAME_FRAMING_SHARE * len(framings):
        notes.append(f"chapter {k}: {framings.count(top)} of {len(framings)} moments are {top}; a wide or an "
                     "action shot would give them room")
    return notes


def normalize_moment(moment: dict) -> dict:
    """Normalize a moment, preserving optional playback speed and source-clock trims."""
    from clipflow.application.editing.retiming import resolve_speeds

    speed = moment.get("speed")
    if speed is not None:
        speed = resolve_speeds([speed], 1)[0]
    line = moment.get("line")
    if type(line) is int:
        line = [line, line]
    elif isinstance(line, (list, tuple)) and len(line) == 2 and all(type(n) is int for n in line):
        line = [line[0], line[1]]
    else:
        line = None
    trim = moment.get("trim")
    return dict(shot=str(moment.get("shot", "")).strip(), saw=str(moment.get("saw", "")).strip(),
                role=str(moment.get("role", "")).strip(),
                **({"line": line} if line else {}),
                **({"speed": speed} if speed is not None else {}),
                **({"hit": float(moment["hit"])} if isinstance(moment.get("hit"), (int, float)) else {}),
                **({"jump": str(moment["jump"]).strip()} if str(moment.get("jump") or "").strip() else {}),
                **({"trim": [float(trim[0]), float(trim[1])]} if isinstance(trim, (list, tuple)) and len(trim) == 2
                   else {}),
                over=[dict(shot=str(o.get("shot", "")).strip(), saw=str(o.get("saw", "")).strip())
                      for o in moment.get("over") or [] if isinstance(o, dict)])


def was_looked(shot: dict, looked: dict) -> bool:
    """Return whether look_shot showed a snapshot shot, by its id or a range holding its middle."""
    c = shot["candidate"]
    middle = (c["source_start"] + c["source_end"]) / 2
    return (any(shot["shot_id"].startswith(p) for p in looked.get("shots", []))
            or any(a <= middle <= b for a, b in looked.get("ranges", [])))


def moment_findings(k: int, chapter: dict, snapshot: dict, looked: Optional[dict],
                    hits: List[dict]) -> Tuple[List[str], List[str], List[str]]:
    """Check one chapter's moments: each is a shot the agent looked at, with what it saw and its role.

    :param hits: Song beats and hits ``{time, strength}`` in the chapter's window.
    :returns: Problems (block the plan), todo (keep it a draft) and notes (hints only).
    """
    from clipflow.application.steps import MAX_FREE_SHOTS, resolve_shot_ids, trim_range
    from clipflow.contracts.retiming import available_playback_duration

    minimum = cut_min_hold(chapter.get("min_hold"))
    problems, todo, notes = [], [], []
    a, b = chapter["source"]
    moments, footage, used = chapter["moments"], 0.0, set()
    measure_playback = "min_hold" in chapter or any("speed" in moment for moment in moments)

    def resolve(j, wanted):
        try:
            return resolve_shot_ids(snapshot, [wanted])[0]
        except ValueError as error:
            problems.append(f"chapter {k} moment {j}: {error}")
            return None

    for j, m in enumerate(moments):
        found = resolve(j, m["shot"])
        if found is None:
            continue
        # The one hard rule: a planned shot is one the agent has seen.
        if looked is not None and not was_looked(found, looked):
            problems.append(f"chapter {k} moment {j}: look_shot {m['shot']} first, then write what you saw in it")
        if not m["saw"]:
            problems.append(f"chapter {k} moment {j}: write saw: who is in frame, close/medium/wide, a face or a "
                            "back, in its first and last frame")
        if not m["role"]:
            problems.append(f"chapter {k} moment {j}: write role: what this moment does in the story")
        start, end = found["candidate"]["source_start"], found["candidate"]["source_end"]
        if "trim" in m:
            try:
                start, end = trim_range(found, m["trim"])
            except ValueError as error:
                problems.append(f"chapter {k} moment {j}: {error}")
                continue
        if end <= a or start >= b:
            problems.append(f"chapter {k} moment {j}: shot {m['shot']} (source {start:.1f}-{end:.1f}) is outside "
                            f"this chapter's source {a:.0f}-{b:.0f}; widen source or pick another shot")
        if "hit" in m and not chapter["music_start"] <= m["hit"] <= chapter["music_start"] + chapter["duration"]:
            problems.append(f"chapter {k} moment {j}: hit {m['hit']:.2f} is outside this chapter's music")
        for o in m["over"]:
            other = resolve(j, o["shot"])
            if other is not None and looked is not None and not was_looked(other, looked):
                problems.append(f"chapter {k} moment {j}: look_shot {o['shot']} first: compare with shots you saw")
            if not o["saw"]:
                problems.append(f"chapter {k} moment {j}: write saw for {o['shot']}, the shot you compared with")
        if not m["over"]:
            notes.append(f"chapter {k} moment {j}: compare {m['shot']} with one more shot of the same idea and "
                         "add it to over")
        if (found["shot_id"], start) not in used:
            used.add((found["shot_id"], start))
            left, right = max(start, a), min(end, b)
            length = (available_playback_duration(left, right, m.get("speed", 1.0))
                      if measure_playback else max(0.0, right - left))
            if (measure_playback or "trim" in m) and right > left and length < minimum:
                problems.append(f"chapter {k} moment {j}: keep at least {minimum:g} s of playback")
            footage += length
    if len(moments) > MAX_FREE_SHOTS:
        problems.append(f"chapter {k}: {len(moments)} moments; keep at most {MAX_FREE_SHOTS}")
    if not moments:
        todo.append(f"chapter {k}: look_shot a shot of {a:.0f}-{b:.0f} s and add a moment")
    elif footage < chapter["duration"]:
        todo.append(f"chapter {k}: your moments' shots hold {footage:.1f} s for {chapter['duration']:.1f} s of "
                    f"music; look_shot more of {a:.0f}-{b:.0f} s and add moments")
    elif not chapter["story"]:
        problems.append(f"chapter {k}: write its story from your moments: what happens in this part of the edit")
    landed = [m["hit"] for m in moments if "hit" in m]
    open_hits = [h for h in hits if h["strength"] >= PLAN_HIT_STRENGTH
                 and not any(abs(h["time"] - t) <= HIT_SECONDS for t in landed)]
    if open_hits:
        notes.append(f"chapter {k}: strong hits with no moment: "
                     + ", ".join(f"{h['time']:.2f} ({h['strength']})" for h in open_hits[:LISTED_HITS])
                     + "; hit=<time> marks intent only. In try_cut, use cut_times for a cut"
                       " or events for a source action")
    return problems, todo, notes


def seam_problems(clips: List[dict], previous: List[List[dict]]) -> List[str]:
    """Name clips that reuse footage of an earlier chapter.

    :param previous: Clips of each earlier chapter, in chapter order.
    """
    problems = []
    for i, clip in enumerate(clips):
        for k, chapter in enumerate(previous):
            if any(clip["source_end"] > c["source_start"] + 0.05 and clip["source_start"] < c["source_end"] - 0.05
                   for c in chapter):
                problems.append(f"clip {i} repeats footage of chapter {k} (source {clip['source_start']:.1f}-"
                                f"{clip['source_end']:.1f}); pick another shot")
                break
    return problems


def seam_notes(clips: List[dict], previous: List[List[dict]]) -> List[str]:
    """Name a back jump in the source across the join with the previous chapter."""
    if not (clips and previous and previous[-1]):
        return []
    jump = previous[-1][-1]["source_start"] - clips[0]["source_start"]
    return [f"clip 0 goes back {jump:.1f} s from the end of the previous chapter; make sure it does not "
            "contradict what the viewer already saw"] if jump > 0 else []


def source_used(clips: List[dict], previous: List[List[dict]], source_end: float) -> Dict[str, Any]:
    """Return the source span used by earlier chapters and by this cut, and source seconds left after both.

    :param source_end: Last source second of the analysed video.
    """
    def span(group):
        return [round(min(c["source_start"] for c in group), 1),
                round(max(c["source_end"] for c in group), 1)] if group else None

    earlier = [c for chapter in previous for c in chapter]
    last = max(c["source_end"] for c in earlier + clips)
    return dict(earlier=span(earlier), this=span(clips), left_after=round(source_end - last, 1))


def picked_sheets(video: PathLike, shots: List[str], catalog: PathLike) -> List[bytes]:
    """Return sheets of the whole shots the agent named, in its order; empty when an id is unknown."""
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.application.steps import resolve_shot_ids
    from clipflow.catalog import SourceCatalog, fingerprint_source

    try:
        with SourceCatalog(Path(catalog)) as database:
            snapshot = database.get_source_analysis(fingerprint_source(video), SOURCE_ANALYSIS_VERSION)
        picked = resolve_shot_ids(snapshot, shots) if snapshot else []
    except (ValueError, OSError):
        return []
    return frame_sheets([(s["candidate"]["file_path"], s["candidate"]["source_start"], s["candidate"]["source_end"])
                         for s in picked])


def quiet_shift(clip: dict, shot: Tuple[float, float], speech: List[Tuple[float, float]]) -> Optional[dict]:
    """Move a talking clip inside its shot to a quiet piece of the same length, or ``None`` when there is none."""
    from clipflow.application.editing.dialogue_timing import quiet_spans

    length = clip["source_end"] - clip["source_start"]
    pieces = [(a, b) for a, b in quiet_spans([(shot[0], shot[1] - 1 / 30)], speech, length) if b - a >= length]
    if not pieces:
        return None
    # The quiet piece nearest the original keeps the edit's order and moment.
    a, _ = min(pieces, key=lambda piece: abs(piece[0] - clip["source_start"]))
    return dict(clip, source_start=a, source_end=a + length)


STILL_HOLD_SECONDS = 3.0  # a shot held this long reads as a pause
STILL_MOTION = 0.05  # motion_score of a nearly frozen shot
LOUD_LEVEL = 7  # look_song energy level (0-9) of a loud passage


def still_under_loud(clips: List[dict], motions: List[Optional[float]], energy: List[dict],
                     voices: List[dict] = ()) -> List[str]:
    """Name clips that hold a still shot for long while the music is loud, as notes.

    :param energy: ``look_song`` windows with ``start``/``end`` relative to the song and a 0-9 ``level``.
    :param voices: Placed lines; a clip a line plays over is left out, since the music is ducked under it.
    """
    # Live 2026-12-10: as a problem it cut a 4 s line's own shot to 2.3 s; a speaker held still is normal.
    problems = []
    for i, (clip, motion) in enumerate(zip(clips, motions)):
        hold = clip["timeline_end"] - clip["timeline_start"]
        if motion is None or hold < STILL_HOLD_SECONDS or motion > STILL_MOTION:
            continue
        if any(voice_overlap(clip, v) >= VOICE_OVERLAP_SECONDS for v in voices):
            continue
        levels = [w["level"] for w in energy if w["start"] < clip["timeline_end"] and w["end"] > clip["timeline_start"]]
        if levels and sum(levels) / len(levels) >= LOUD_LEVEL:
            problems.append(f"clip {i} holds a still shot {hold:.1f} s while the music is loud "
                            f"(level {max(levels)}); a moving shot or one more cut may fit better")
    return problems


OTHER_SCENE_SECONDS = 20.0  # a shot this far from its line in the source belongs to another scene
EARLY_LINE_SECONDS = 0.3  # a line spoken this long before its clip's shot starts belongs to the shot before


def scene_notes(voices: List[dict], shot_of: List[Optional[Tuple[float, float]]]) -> List[str]:
    """Name lines laid over a shot from another scene, so the agent checks that no one else talks there."""
    notes = []
    for v in voices:
        k = v["at_clip"]
        shot = shot_of[k] if 0 <= k < len(shot_of) else None
        if shot and (v["source_start"] > shot[1] + OTHER_SCENE_SECONDS or v["source_end"] < shot[0] - OTHER_SCENE_SECONDS):
            notes.append(f"line {v['line']} (source {v['source_start']:.1f}) plays over clip {k}, a shot from "
                         f"{shot[0]:.1f} s, another scene: its lips will not match; check on the sheet that no "
                         "other character talks there and no mouth moves to other words")
        elif shot and shot[0] - OTHER_SCENE_SECONDS <= v["source_start"] < shot[0] - EARLY_LINE_SECONDS:
            notes.append(f"line {v['line']} is spoken at {v['source_start']:.1f} s, before clip {k}'s shot starts "
                         f"({shot[0]:.1f} s): its own shot is the one before, and its voice may start over the "
                         "clip before this one")
    return notes


LINE_OVERRUN_SECONDS = 1.0  # a line running this far into the next clip is heard over another picture


def voice_overlap(clip: dict, voice: dict) -> float:
    """Return the seconds a placed line plays over a clip, on the timeline."""
    return max(0.0, min(clip["timeline_end"], voice["at"] + voice["duration"])
               - max(clip["timeline_start"], voice["at"]))


def overrun_notes(clips: List[dict], voices: List[dict], shot_of: List[Optional[Tuple[float, float]]]) -> List[str]:
    """Name lines that run on past their clip into the next one, with how long the line's shot is.

    :param shot_of: Source range of each clip's shot, or ``None`` when unknown.
    """
    notes = []
    for v in voices:
        k = v["at_clip"]
        if not 0 <= k < len(clips) - 1:
            continue
        over = v["at"] + v["duration"] - clips[k]["timeline_end"]
        if over > LINE_OVERRUN_SECONDS:
            room = f" (its shot has {shot_of[k][1] - shot_of[k][0]:.1f} s)" if shot_of[k] else ""
            notes.append(f"line {v['line']} runs {over:.1f} s past clip {k} into clip {k + 1}; hold clip {k} "
                         f"longer{room}, or make sure clip {k + 1} shows the speaker")
    return notes


HOLDS_SLACK = 0.1  # wished holds within 10% of the chapter are scaled quietly


def holds_problem(holds: Optional[List[Optional[float]]], duration: float,
                  min_hold: Optional[float] = None) -> Optional[str]:
    """Name holds that ask for clearly more or less time than the chapter has, else ``None``.

    Live 2026-12-10: holds of 27.1 s for 20 s were scaled by 0.74 and the short clips, already at the
    floor, left the whole cut to the long face shots (3.2 s became 1.4 s).
    """
    given = [h for h in holds or [] if type(h) in (int, float)]
    if not given:
        return None
    wished = math.fsum(given) + cut_min_hold(min_hold) * (len(holds) - len(given))
    if wished > duration * (1 + HOLDS_SLACK):
        extra = wished - duration
        return (f"holds ask for {wished:.1f} s but this chapter has {duration:.1f} s; take out {extra:.1f} s: "
                f"drop about {math.ceil(extra / (wished / len(holds)))} clips or shorten holds, and keep the "
                "ones that matter long")
    if len(given) == len(holds) and wished < duration * (1 - HOLDS_SLACK):
        return f"holds ask for {wished:.1f} s of {duration:.1f} s; raise them or add a shot"
    return None


def ending_problems(needs: List[int], planned_needs: List[str]) -> List[str]:
    """Check the closing shot against the agent's last planned need."""
    last = len(planned_needs) - 1
    if needs and needs[-1] != last:
        return [f'the edit ends with this chapter: its last shot must show the ending, '
                f'need {last} ("{planned_needs[last]}")']
    return []


def try_cut(
    video: PathLike,
    shots: Optional[List[str]],
    audio: PathLike,
    output: PathLike,
    *,
    music_start: float,
    duration: float,
    catalog: PathLike,
    music: Optional[PathLike] = None,
    lines: Optional[List[dict]] = None,
    previous: Optional[List[PathLike]] = None,
    chapter: Optional[dict],
    needs: Optional[List[int]] = None,
    trims: Optional[List[Optional[List[float]]]] = None,
    holds: Optional[List[Optional[float]]] = None,
    looked: Optional[dict] = None,
    own_lines: bool = False,
    events: Optional[List[dict]] = None,
    speeds: Optional[List[Optional[float]]] = None,
    ramps: Optional[List[dict]] = None,
    include_words: bool = False,
    auto_shift: bool = False,
    cut_times: Optional[List[Optional[float]]] = None,
    retiming: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """Lay the agent's shots on the beats, start its lines on their clips, and report problems plus sheets.

    A cut that cannot be timed is reported in ``problems``, not raised, so the agent can fix it.

    :param output: New ``.mp4`` path; the assembly, plan, timing and ``.voices.json`` are written next to it.
    :param include_words: Return preview-clock words and save them beside the selected plan only.
    :param lines: Select ``find_lines`` segments and either ``at_clip`` or ``at_music`` in original song seconds.
    :param previous: Plans of the song's earlier chapters, in order; repeats and the join are checked.
    :param chapter: This cut's plan_song chapter with the plan's ``brief`` and ``plan_status``; ``None`` or a
        plan with problems refuses the cut. A ``final`` chapter's last shot must show its last need.
    :param shots: Shot ids in edit order; ``None`` takes the chapter's moments, with their trims and lines
        unless ``trims`` or ``lines`` are given.
    :param needs: Index of the chapter need each shot shows, one per shot; ``.chapter.json`` keeps them per clip.
    :param looked: What look_shot showed, as for ``plan_song``; clips of shots never looked at get a note.
    :param trims: Per shot ``None`` or ``[in, out]`` source seconds to keep; clips, and their later moves to a
        quiet piece or a line's mouth, stay inside it.
    :param holds: Per shot ``None`` or desired seconds on screen; soft, scaled to ``duration`` when they do
        not add up, and each clip shows the ``wanted`` hold next to its real one.
    :param retiming: Sparse overrides in shot order. Omitted clips play at 1x.
    :param ramps: Optional per-clip entry and exit multipliers of the mean speed.
    :param speeds: Override planned multipliers in shot order. Clip-bound source dialogue restores normal speed.
    :param events: One optional source event per clip, targeted in original song seconds.
        Each aligned clip reports its predicted chapter preview frame and signed offset in milliseconds.
    :param cut_times: Fixed song seconds between consecutive shots, with None for free cuts.
    :param auto_shift: Allow shifts within the trim to avoid unvoiced speech and edge cuts.
    :param own_lines: Opt into adding whole lines for unvoiced speech when no new problems arise.
        The voiced attempt is written as a ``-voiced`` sibling of ``output``.
    :returns: ``status`` ("ok" or "problems"), ``brief``, ``story``, ``problems``, ``notes`` (source order
        jumps; they do not block apply_cut), ``plan``, ``clips`` (each with its ``need``), ``voices``,
        ``source_used`` and ``sheets``.
    """
    result = _cut_attempt(
        video, shots, audio, output, music_start=music_start, duration=duration, catalog=catalog,
        music=music, lines=lines, previous=previous, chapter=chapter, needs=needs, trims=trims,
        holds=holds, looked=looked, own_lines=own_lines, events=events, speeds=speeds, ramps=ramps, retiming=retiming,
        auto_shift=auto_shift, cut_times=cut_times, word_snapshot={} if include_words else None,
    )
    if include_words and result["plan"]:
        plan = Path(result["plan"])
        path = cut_artifact(plan, ".words.json")
        payload = {k: result[k] for k in ("plan", "transcript_id", "word_time_basis", "voices")}
        write_json_atomic(path, payload, ensure_ascii=False, overwrite=False)
        result["words_path"] = str(path)
    return result


def _cut_attempt(
    video, shots, audio, output, *, music_start, duration, catalog, music, lines, previous, chapter,
    needs, trims, holds, looked, own_lines, events, speeds, ramps, retiming, auto_shift, cut_times, word_snapshot,
) -> Dict[str, Any]:
    """Resolve one candidate, sharing the first requested transcript revision across retries."""
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.application.editing.retiming import attach_ramp, protect_dialogue_speeds, resolve_ramps
    from clipflow.application.steps import free_edit, resolve_shot_ids, trim_range
    from clipflow.catalog import SourceCatalog, fingerprint_source

    brief, story = (chapter or {}).get("brief"), (chapter or {}).get("story")

    def failed(problem, sheets=()):
        return dict(status="problems", brief=brief, story=story, problems=[problem], notes=[], plan=None, clips=[],
                    voices=[], sheets=list(sheets))

    if chapter is None:
        return failed(f"no plan_song chapter covers {music_start:.2f} s for {duration:.2f} s; "
                      "call look_song, then plan_song (one chapter is enough for a short edit)")
    if chapter.get("plan_status", "ok") == "draft":
        return failed("the plan is a draft: look_shot more shots and add the moments plan_song asks for, then cut")
    if chapter.get("plan_status", "ok") != "ok":
        return failed("the plan still has problems; fix them with plan_song until its status is ok, then cut")
    planned_needs, final = chapter["needs"], bool(chapter.get("final"))
    moments = chapter.get("moments") or []
    if shots is None:
        if not moments:
            return failed("give shots, or plan moments with plan_song and leave shots out to cut them")
        shots, needs = [m["shot"] for m in moments], list(range(len(moments)))
        if retiming is None and speeds is None and any("speed" in m for m in moments):
            speeds = [m.get("speed") for m in moments]
        if trims is None and any("trim" in m for m in moments):
            trims = [m.get("trim") for m in moments]
        if lines is None and any("line" in m for m in moments):
            lines = [dict(segments=m["line"], at_clip=j) for j, m in enumerate(moments) if "line" in m]
    needs = needs if needs is not None else []
    if len(needs) != len(shots) or any(type(n) is not int or not 0 <= n < len(planned_needs) for n in needs):
        return failed(f"give needs: one index of this chapter's {len(planned_needs)} needs per shot "
                      f"(0-{len(planned_needs) - 1}), e.g. needs=[0, 0, 1, 2] for four shots")
    problem = holds_problem(holds, duration, chapter.get("min_hold"))
    if problem:
        return failed(problem)

    def cut_evidence():
        """Resolve dialogue and kept source ranges together for timing and review."""
        source_id = fingerprint_source(video)
        with SourceCatalog(Path(catalog)) as database:
            pinned = [row["transcript_id"] for row in lines or [] if isinstance(row, dict) and "transcript_id" in row]
            if word_snapshot is None and not pinned:
                speech = source_speech(database, source_id)
                analysis = load_transcript(database, source_id)
            else:
                from clipflow.application.editing.dialogue_timing import spoken_spans

                evidence = word_snapshot if word_snapshot is not None else {}
                if not evidence:
                    revision, transcript = transcript_snapshot(database, source_id)
                    evidence.update(source=source_id, revision=revision, transcript=transcript)
                if evidence["source"] != source_id:
                    raise ValueError("Source changed during dialogue selection")
                if any(not revision or revision != evidence["revision"] for revision in pinned):
                    raise ValueError("transcript_id changed; refresh find_lines before selecting dialogue")
                analysis = evidence["transcript"]
                speech = spoken_spans(analysis.model_dump(mode="json")) if analysis is not None else None
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
        if lines and analysis is None:
            analysis = manual_audio(video, lines)
        spans = line_spans(analysis, lines) if lines else []
        picked = resolve_shot_ids(snapshot, shots, allow_repeats=True) if snapshot else []
        if trims is not None and len(trims) != len(shots):
            raise ValueError(f"give trims: one [in, out] or null per shot; got {len(trims)} for {len(shots)} shots")
        kept = [trim_range(s, trims[i] if trims else None) for i, s in enumerate(picked)]
        return speech, analysis, snapshot, spans, picked, kept

    # Only a retimed line needs source evidence before the original timing checks.
    evidence = None
    locks = []
    try:
        if retiming is not None:
            from clipflow.application.editing.retiming import expand_retiming

            if speeds is not None or ramps is not None:
                raise ValueError("Use retiming alone or the legacy speeds and ramps.")
            speeds, ramps = expand_retiming(retiming, len(shots))
        requested, curves = resolve_ramps(ramps, speeds, len(shots))
        rates = requested
        if lines and (curves or any(rate != 1.0 for rate in requested)):
            evidence = cut_evidence()
            _, _, snapshot, spans, _, kept = evidence
            if snapshot is None:
                return failed(f"Index {Path(video).name} first")
            bound = [span for span in spans if "at_clip" in span]
            rates, locks = protect_dialogue_speeds(requested, kept, bound)
            for span in bound:
                i = span["at_clip"]
                a, b = kept[i]
                if i in curves and a < span["source_end"] and span["source_start"] < b:
                    curves.pop(i)
                    if i not in locks:
                        locks.append(i)
    except ValueError as error:
        return failed(str(error))
    corrections = [f"clip {i} restored from {requested[i]:g}x to 1.0x to preserve dialogue lip sync" for i in locks]
    try:
        result = free_edit(video, shots, audio, output, music_start=music_start, duration=duration,
                           catalog=catalog, music=music, brief=brief or "",
                           purposes=[planned_needs[n] for n in needs],
                           trims=trims, holds=holds,
                           **({"cut_times": cut_times} if cut_times is not None else {}),
                           **({"min_hold": chapter["min_hold"]} if "min_hold" in chapter else {}),
                           **({"speeds": rates} if speeds is not None or curves else {}))
    except ValueError as error:
        # Live f565: 10 of 18 tries failed with a bare timing error and no picture to fix it from.
        failure = failed(getattr(error, "diagnosis", None) or str(error), picked_sheets(video, shots, catalog))
        failure["notes"] = corrections
        return failure
    try:
        speech, analysis, snapshot, spans, picked, kept = evidence or cut_evidence()
    except ValueError as error:
        return failed(str(error))
    plan_path = Path(result["plan"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    shots_by_range = [(s["candidate"]["source_start"], s["candidate"]["source_end"], s["shot_id"])
                      for s in (snapshot or {}).get("shots", [])]

    def owner(clip):
        # By position: a shot used twice with two trims owns two clips with their own need and hold.
        for i, (a, b) in enumerate(kept):
            if a - 0.05 <= clip["source_start"] and clip["source_end"] <= b + 0.05:
                return a, b, picked[i]["shot_id"], i
        for a, b, sid in shots_by_range:
            if a - 0.05 <= clip["source_start"] and clip["source_end"] <= b + 0.05:
                return a, b, sid, None
        return None

    owners = [owner(c) for c in plan["clips"]]
    timed, aligned = plan["clips"], {}
    if events or cut_times is not None:
        timing = json.loads(Path(result["timing"]).read_text(encoding="utf-8"))
    if events:
        from clipflow.application.editing.event_alignment import align_events

        try:
            timed, aligned = align_events(timed, events, timing, plan["music_start"], curves)
        except ValueError as error:
            return failed(str(error))
    try:
        clips, voices, problems = place_lines(timed, spans, [o[:2] if o else None for o in owners])
    except ValueError as error:
        return failed(str(error))
    for i in aligned:
        if abs(clips[i]["source_start"] - timed[i]["source_start"]) > 1e-9:
            return failed(f"clip {i}: dialogue sync conflicts with the event, change its target or line")
    # Live f565: "pick a quieter shot" made the agent swap action for still scenery; a quiet part of
    # the same shot keeps the action.
    fixed = [f"clip {i} shifted by {(c['source_start'] - raw['source_start']) * 1000:+.3f} ms for dialogue"
             for i, (c, raw) in enumerate(zip(clips, timed)) if c["source_start"] != raw["source_start"]]
    for i, (clip, found) in enumerate(zip(clips, owners)):
        exempt = [(v["source_start"], v["source_end"]) for v in voices if in_sync(clip, v)]
        if (auto_shift and i not in aligned and speech and found and not exempt and source_speech_fraction(
                clip["source_start"], clip["source_end"], speech) >= MOSTLY_SPEECH):
            moved = quiet_shift(clip, found[:2], speech)
            if moved is not None:
                clips[i] = moved
                fixed.append(f"clip {i} moved to a quiet part of its shot")
    edge_notes = []
    for i, (clip, found) in enumerate(zip(clips, owners)):
        room = found[:2] if auto_shift and found and i not in aligned else None
        slid, note = clear_edges(clip, room, i, [v for v in voices if in_sync(clip, v)])
        if slid is not clip:
            clips[i] = slid
            fixed.append(note)
        elif note:
            edge_notes.append(note)
    spoken = [(n, s.words[0].start if s.words else s.start, s.words[-1].end if s.words else s.end)
              for n, s in enumerate(analysis.segments if analysis is not None else []) if s.text.strip()]
    found, offers = cut_findings(clips, speech, voices, spoken)
    # Transcript timing can suggest where to look. Only a motion review establishes visible speech.
    diagnostics = [dict(code="review_dialogue", severity="warning", message=m) for m in found]
    muted = muted_spans(video)
    for span in spans:
        if any(a <= span["source_start"] and span["source_end"] <= b for a, b in muted):
            return failed(f"line {span['line']} has no source audio; remove it or choose another line")
    for i, clip in enumerate(clips):
        a, b = clip["source_start"], clip["source_end"]
        if muted_share(a, b, muted) >= MUTED_SHARE:
            edge_notes.append(f"clip {i} overlaps a part with no sound ({muted_text(a, b, muted)}); "
                              f"{MUTED_NOTE}")
    motion_by_shot = {s["shot_id"]: s["candidate"].get("motion_score") for s in (snapshot or {}).get("shots", [])}
    song = Path(music).with_name("song.json") if music is not None else None
    if song is not None and song.is_file():
        energy = json.loads(song.read_text(encoding="utf-8")).get("energy", [])
        edge_notes += still_under_loud(clips, [motion_by_shot.get(o[2]) if o else None for o in owners], energy,
                                        voices)
    earlier = [json.loads(Path(p).read_text(encoding="utf-8"))["clips"] for p in previous or []]
    notes = (corrections + edge_notes + overrun_notes(clips, voices, [o[:2] if o else None for o in owners])
             + scene_notes(voices, [o[:2] if o else None for o in owners]) + order_notes(clips))
    if looked is not None:
        by_id = {s["shot_id"]: s for s in (snapshot or {}).get("shots", [])}
        unseen = sorted({i for i, o in enumerate(owners) if o and o[2] in by_id and not was_looked(by_id[o[2]], looked)})
        notes += [f"clip {i}: you did not look_shot this shot; look at it before you keep it" for i in unseen]
    ideals = json.loads(Path(result["assembly"]).read_text(encoding="utf-8")).get("holds") if holds else None
    # Every wish is scaled by one factor; the first given hold shows it.
    scale = next((ideals[i] / h for i, h in enumerate(holds or []) if h is not None), 1.0) if ideals else 1.0
    if abs(scale - 1) > 0.01:
        notes.append(f"holds add up to {duration / scale:.1f} s for {duration:g} s of music; "
                     f"each was scaled by {scale:.2f}")
    if earlier:
        problems += seam_problems(clips, earlier)
        notes = seam_notes(clips, earlier) + notes
    outside = off_plan(clips, chapter["source"])
    range_indices = list(range(len(problems), len(problems) + len(outside)))
    problems += outside
    # The agent's own plan is what the cut is checked against: an idea left without a shot is named.
    problems += [f'need {k} ("{text}") has no shot; add one or change the plan with plan_song'
                 for k, text in enumerate(planned_needs) if k not in needs]
    if final:
        problems += ending_problems(needs, planned_needs)
    clip_needs = [needs[o[3]] if o and o[3] is not None else None for o in owners]
    # Live 36cd: chapter 3 spent the story's ending and chapter 4 went back 221 s; show how far the song got.
    end = max((s["candidate"]["source_end"] for s in (snapshot or {}).get("shots", [])), default=0.0)
    try:
        for i, curve in curves.items():
            clip = clips[i]
            if any(voice_overlap(clip, v) > 0 for v in voices):
                notes.append(f"clip {i}: verify no visible speech over retimed dialogue")
            clips[i] = attach_ramp(clip, curve)
    except ValueError as error:
        return failed(str(error))
    if voices or fixed or aligned or curves:
        # Keep the final source ranges after event placement and dialogue checks.
        write_json_atomic(plan_path, dict(plan, clips=clips), ensure_ascii=False)
    if voices:
        write_json_atomic(Path(output).with_suffix(".voices.json"), dict(voices=voices), ensure_ascii=False,
                          overwrite=False)
    write_json_atomic(Path(output).with_suffix(".check.json"),
                      dict(status="problems" if problems else "ok", problems=problems,
                           range_indices=range_indices, dialogue_diagnostics=diagnostics), overwrite=False)
    write_json_atomic(Path(output).with_suffix(".chapter.json"),
                      dict(brief=brief, story=story, needs=planned_needs, clip_needs=clip_needs, final=final,
                           saws=[m["saw"] for m in moments],
                           **({"events": list(aligned.values())} if aligned else {})),
                      ensure_ascii=False, overwrite=False)
    starts = {v["at_clip"]: v["line"] for v in voices}
    listed = [dict(scene=i, shot=o[2][:SHOT_ID_CHARS] if o else None,
                   **({"requested_speed": requested[i], "speed": rates[i]} if speeds is not None or ramps else {}),
                   **({"ramp": curves[i].model_dump()} if i in curves else {}),
                   at=[round(c["timeline_start"], 2), round(c["timeline_end"], 2)],
                   source=[round(c["source_start"], 2), round(c["source_end"], 2)],
                   speech=source_speech_fraction(c["source_start"], c["source_end"], speech) if speech else None,
                   need=planned_needs[n] if n is not None else None,
                   **({"saw": moments[n]["saw"]} if n is not None and n < len(moments) else {}),
                   **({"wanted": ideals[o[3]]} if ideals and o and o[3] is not None else {}),
                   **({"event": aligned[i]} if i in aligned else {}),
                   **({"line_starts": starts[i]} if i in starts else {}))
              for i, (c, o, n) in enumerate(zip(clips, owners, clip_needs))]
    if own_lines and offers:
        def again(added, name):
            return _cut_attempt(
                video, shots, audio, Path(output).with_name(f"{Path(output).stem}-{name}.mp4"),
                music_start=music_start, duration=duration, catalog=catalog, music=music,
                lines=[*(lines or []), *added], previous=previous, chapter=chapter, needs=needs,
                trims=trims, holds=holds, looked=looked, own_lines=False, speeds=speeds, events=events, ramps=ramps, retiming=None,
                auto_shift=auto_shift, cut_times=cut_times, word_snapshot=word_snapshot,
            )

        tries = [offers] + ([[line] for line in offers] if len(offers) > 1 else [])
        chosen = []
        for k, added in enumerate(tries):
            added = [*chosen, *added] if k else added
            voiced = again(added, "voiced" if not k else f"voiced{k}")
            warnings = {item["message"] for item in voiced.get("dialogue_diagnostics", [])}
            if not (set(voiced["problems"]) - set(problems) or warnings - set(found)):
                chosen, best = added, voiced
                if not k:
                    break
        if chosen:
            texts = {v["at_clip"]: v["text"] for v in voiced_lines(best)}
            best["notes"] = [f'clip {line["at_clip"]} talked with no voice; it now speaks its own line '
                             f'{line["segments"][0]} ("{texts.get(line["at_clip"], "")}"), whole. If the edit gets '
                             "too talky, pick a quiet shot or trim it to its quiet part" for line in chosen] + best["notes"]
            return best
    sheets = cut_sheets([(c["asset_path"], c["source_start"], c["source_end"]) for c in clips])
    listed_voices = list_voices(voices)
    extra = dict(dialogue_diagnostics=diagnostics) if diagnostics else {}
    slow = [i for i, clip in enumerate(clips)
            if clip.get("speed", 1) < 1 and not clip.get("time_map")
            and not any(voice_overlap(clip, voice) > 0 for voice in voices)]
    if slow:
        extra["picture_review"] = {
            "constant_slow_clips": slow,
            "review": "Speed alone uses source frames. If continuous motion stutters, compare interpolation='rife' "
                      "in those try_cut retiming entries. Retain other overrides and check speech and cuts.",
        }
    if voices:
        extra["dialogue_intervals"] = speech_review.intervals(clips, voices)
    if cut_times is not None:
        fps, origin = timing["timing"]["fps"], plan["music_start"]
        cuts = []
        for i, target in enumerate(cut_times):
            if target is None:
                continue
            at = clips[i]["timeline_end"]
            frame = preview_frame(at, origin, fps)
            preview = origin + frame / fps
            cuts.append(dict(after_clip=i, requested_song_time=target, timeline_time=at,
                             preview_frame=frame, fps=fps, preview_song_time=round(preview, 6),
                             offset_ms=round((preview - target) * 1000, 3)))
        extra["cut_report"] = cuts
    if word_snapshot is not None:
        from clipflow.application.editing.caption_words import caption_words

        extra.update(word_time_basis="preview_seconds", transcript_id=word_snapshot["revision"])
        if voices:
            origin = plan.get("music_start", music_start)
            stop = plan.get("music_end", origin + duration)
            timings = caption_words(analysis, lines, voices, origin, stop)
            for index, row in enumerate(listed_voices):
                row.update(timings[index])
    return dict(status="problems" if problems else "ok", brief=brief, story=story, problems=problems, notes=notes,
                fixed=fixed, plan=str(plan_path), clips=listed, voices=listed_voices,
                source_used=source_used(clips, earlier, end), sheets=sheets, **extra)


def list_voices(voices: List[dict]) -> List[dict]:
    """Include exact song and source times alongside legacy display values."""
    listed = []
    for v in voices:
        row = dict(line=v["line"], text=v["text"], at=v["at"] if "at_music" in v else round(v["at"], 2),
                   duration=round(v["duration"], 2), at_clip=v["at_clip"], source_start=v["source_start"],
                   source_end=v["source_end"], song_start=v["at"], song_end=v["at"] + v["duration"])
        row.update({key: v[key] for key in ("at_music", "offset", "relative_clip", "gain", "duck_db", "audio", "word_sync")
                    if key in v})
        listed.append(row)
    return listed


def voiced_lines(result: dict) -> List[dict]:
    """Return a try_cut result's placed voices with their clips."""
    return [v for v in result.get("voices", []) if "at_clip" in v]


FITS_NEED = ("yes", "partly", "no")
VOICE_OVERLAP_SECONDS = 0.3  # only for the still-shot energy heuristic


def look_marker(plan: Path) -> Path:
    """Return the file that keeps check_cut's progress: the clip on screen and the answers so far."""
    return cut_artifact(plan, ".looked.json")


def clip_sheet(clip: dict, k: int) -> List[bytes]:
    """Return one large row of a clip's start, middle and end frame, headed "clip k START" and so on."""
    from clipflow.scenes import create_timed_frame_sheets

    a, b = clip["source_start"], clip["source_end"]
    edge = min(0.05, (b - a) / 4)
    marks = (("START", a + edge), ("MIDDLE", (a + b) / 2), ("END", b - edge))
    if clip.get("time_map"):
        from clipflow.contracts.plan import TimelineClip

        item = TimelineClip.model_validate(clip)
        frames = item.time_map.sample_frames(max(1, round(item.clip_duration * 30)))
        marks = (("START", frames[0]), ("MIDDLE", frames[len(frames) // 2]), ("END", frames[-1]))
    return create_timed_frame_sheets(clip["asset_path"], [t for _, t in marks], column_width=512, columns=3,
                                     per_sheet=3, labels=[f"clip {k} {name}" for name, _ in marks])


def voiced_clips(plan: Path) -> Dict[int, int]:
    """Map each clip of a tried cut that a line plays over to that line's index, from ``.voices.json``."""
    path = cut_artifact(plan, ".voices.json")
    if not path.is_file():
        return {}
    clips = json.loads(plan.read_text(encoding="utf-8"))["clips"]
    voiced = {}
    for voice in json.loads(path.read_text(encoding="utf-8"))["voices"]:
        a, b = voice["at"], voice["at"] + voice["duration"]
        for k, clip in enumerate(clips):
            if min(b, clip["timeline_end"]) > max(a, clip["timeline_start"]):
                voiced.setdefault(k, voice["line"])
    return voiced


def cut_chapter(plan: Path) -> Optional[dict]:
    """Return the plan chapter a try_cut plan was cut for (``brief``, ``story``, ``needs``, ``clip_needs``, ``saws``).

    ``None`` for a cut made before plans were required.
    """
    path = cut_artifact(plan, ".chapter.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def check_cut(plan: PathLike, answer: Optional[dict] = None) -> Dict[str, Any]:
    """Show a tried cut one clip at a time; each answer is about the clip just shown, then the next one shows.

    Live 2026-12-10: shown 4 clips per sheet with 8 questions, the agent answered in 4 s from the lines' text
    and called a back, a white flash and a ceiling "face"; asked about one frame next to it, it was right.

    :param plan: The ``.edit_plan.json`` try_cut returned; ``.looked.json`` keeps the progress and
        ``.seen.json`` the finished check.
    :param answer: ``{first, last, fits, bad, speech}`` plus ``isolation`` keyed by line ID for placed voices,
        for a clip with a planned need whether it shows it ("yes", "partly" or "no"), and a bad frame or "none". ``None`` shows the clip
        on screen again, or clip 0 at the start.
    :returns: While clips are left: ``status`` "look", ``clip``, ``clips``, ``planned`` (the moment's saw or
        need), ``line``, ``ask``, ``problems`` with the last answer and ``sheets``. After the last clip:
        ``status`` ("ok" or "problems"), ``problems``, ``seen``, ``brief``, ``story`` and, when ok, ``next``.
    """
    plan = Path(plan)
    clips = json.loads(plan.read_text(encoding="utf-8"))["clips"]
    count, chapter = len(clips), cut_chapter(plan) or {}
    clip_needs = chapter.get("clip_needs") or [None] * count
    saws, needs = chapter.get("saws") or [], chapter.get("needs") or []
    voiced = voiced_clips(plan)
    marker = look_marker(plan)
    signature = speech_review.revision(plan, clips)
    voices = speech_review.read(plan, ".voices.json").get("voices", [])
    state = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else None
    if state and (state.get("revision") != signature or state["shown"] >= count
                  or any("isolation" not in row for row in state["answers"].values())):
        state = None
    problems = []

    def show(k):
        from clipflow.application.editing.picture_review import clip_review

        write_json_atomic(marker, dict(shown=k, answers=(state or {}).get("answers", {}), revision=signature))
        write_json_atomic(cut_artifact(plan, ".seen.json"), dict(problems=["speech review in progress"]))
        n = clip_needs[k] if k < len(clip_needs) else None
        planned = saws[n] if n is not None and n < len(saws) else needs[n] if n is not None and n < len(needs) else None
        ask = (f"clip {k} of {count}" + (f": you planned it as \"{planned}\"" if planned else "")
               + ". What do its FIRST and its LAST frame show: who is in frame, close/medium/wide, a face or a back?"
               + (f" Line {voiced[k]} plays over it: who is seen while it plays?" if k in voiced else "")
               + (" fits: does it show its need, yes, partly or no?" if n is not None else "")
               + " bad: is any frame washed out, a flash, black, or an object instead of a person? Say what, or none."
               + " Answer with answer={first, last" + (", fits" if n is not None else "") + ", bad, speech}.")
        placed = [v for v in voices if voice_overlap(clips[k], v) > 0]
        ask += " " + speech_review.ASK
        if placed:
            ask += (f' Listen to each original line, including offscreen speech. Add isolation={{"{placed[0]["line"]}":'
                    '"clean"} with one entry per line ID in voices. Use clean only for clear originals, '
                    'noisy for distracting background, compared after listening to the same original and isolated '
                    'passage (try separate_audio and listen_audio), or unknown if unable to listen. '
                    'Noisy or unknown lines need further review. Keep the clearer version.')
        return dict(status="look", clip=k, clips=count, planned=planned, line=voiced.get(k), ask=ask,
                    picture=clips[k], voices=placed,
                    problems=problems, brief=chapter.get("brief"), story=chapter.get("story"),
                    picture_review=clip_review(clips[k], k, k in voiced), sheets=clip_sheet(clips[k], k))

    if answer is None or state is None:
        if answer is not None:
            problems.append("answer the clip check_cut shows: start with only the plan")
        state = state if answer is None and state else dict(shown=0, answers={})
        return show(state["shown"])
    k = state["shown"]
    n = clip_needs[k] if k < len(clip_needs) else None
    first, last = str(answer.get("first", "")).strip(), str(answer.get("last", "")).strip()
    fits = str(answer.get("fits", ""))
    bad = str(answer.get("bad", "")).strip()
    speech = answer.get("speech")
    issue = speech_review.problem(clips[k], voices, speech)
    if issue and (speech in speech_review.FAILURES or (isinstance(speech, list) and speech)):
        rejected = dict(status="rejected", problems=[f"clip {k}: {issue}"], clip=k, speech=speech,
                        next="replace voices with revise_dialogue or change picture with try_cut")
        write_json_atomic(cut_artifact(plan, ".seen.json"), rejected)
        return rejected
    if not first or not last:
        problems.append(f"clip {k}: write what its first and its last frame show")
        return show(k)
    if not bad:
        problems.append(f"clip {k}: write bad: a washed-out, flash or black frame, or an object instead of a "
                        "person, or none")
        return show(k)
    if n is not None and fits not in FITS_NEED:
        problems.append(f'clip {k}: say whether it shows its need "{needs[n]}": fits yes, partly or no')
        return show(k)
    if issue:
        problems.append(f"clip {k}: {issue}")
        return show(k)
    isolation = {}
    reported = answer.get("isolation")
    for voice in voices:
        if voice_overlap(clips[k], voice) <= 0:
            continue
        line = str(voice["line"])
        status = reported.get(line) if isinstance(reported, dict) else None
        if status not in ("clean", "noisy", "compared"):
            problems.append(f"clip {k}, line {line}: listen and report isolation for this line")
        elif requires_isolation_review(has_dialogue=True, has_background_noise=status != "clean",
                                       isolation_compared=status == "compared"):
            problems.append(f"clip {k}, line {line}: compare the original and isolated dialogue before accepting this clip")
        else:
            isolation[line] = status
    if problems:
        return show(k)
    state["answers"][str(k)] = dict(clip=k, first=first, last=last, bad=bad, speech=speech, isolation=isolation,
                                    **({"fits": fits} if n is not None else {}))
    if k + 1 < count:
        return show(k + 1)
    seen = [state["answers"][str(i)] for i in range(count) if str(i) in state["answers"]]
    for item in seen:
        if item.get("fits") in ("partly", "no"):
            i = item["clip"]
            ends = " ends the edit and" if chapter.get("final") and i == count - 1 else ""
            problems.append(f'clip {i}{ends} should show "{needs[clip_needs[i]]}" but shows {item["first"]} ... '
                            f"{item['last']}; pick a shot that does, or change the plan with plan_song")
        # Live 2026-12-10: a washed-out frame and a closed gate passed as fits yes; the agent had seen both.
        if item.get("bad", "none").strip(" .").lower() not in ("none", "no", ""):
            problems.append(f"clip {item['clip']} has a bad frame: {item['bad']}; trim it off or pick another shot")
    write_json_atomic(marker, dict(shown=count, answers=state["answers"]), ensure_ascii=False)
    result = dict(status="problems" if problems else "ok", problems=problems, brief=chapter.get("brief"),
                  story=chapter.get("story"))
    if not problems:
        # Live 2026-12-10: an ok with no next step read as the end; two runs stopped before rendering.
        result["next"] = NEXT_RENDER
    write_json_atomic(cut_artifact(plan, ".seen.json"),
                      dict(result, seen=seen, speech_revision=signature), ensure_ascii=False)
    return dict(result, seen=seen)


NEXT_RENDER = ("apply_cut this plan, call apply_cut again every ~20 s until state is done, then look_final: "
               "the edit is not finished until you looked at it")
FINAL_LOOK_SECONDS = 0.3  # frames this far either side of a cut, and after a line starts
FINAL_ASK = ("for each line, what the viewer sees as it starts; the worst cut and why; redo: true if you will "
             "change the cut, or keep: why it stays. Answer with answer={lines, worst, redo, keep}.")


def final_marks(final_plan: dict) -> List[Tuple[float, str]]:
    """Mark cuts and line starts in preview seconds, sampling the shot when neither exists."""
    clips = final_plan["clips"]
    origin, end = clips[0]["timeline_start"], clips[-1]["timeline_end"]
    marks = []
    for i, clip in enumerate(clips[:-1]):
        t = clip["timeline_end"] - origin
        marks += [(t - FINAL_LOOK_SECONDS, f"cut {i}|{i + 1} before"), (t + FINAL_LOOK_SECONDS, f"cut {i}|{i + 1} after")]
    for j, line in enumerate(final_plan.get("dialogue_overlays") or []):
        marks.append((line["timeline_start"] - origin + FINAL_LOOK_SECONDS, f"line {j} starts"))
    length = end - origin
    if not marks:
        labels = ("start", "middle", "end")
        return list(zip(shot_frame_times(0.0, length, len(labels)), labels))
    return sorted((min(max(t, 0.0), length - 0.05), label) for t, label in marks)


def look_final(final_plan: PathLike, video: PathLike, answer: Optional[dict] = None, *,
               expected_speech: Optional[List[str]] = None) -> Dict[str, Any]:
    """Show frames of a rendered edit around every cut and at every line's start, and record what was seen.

    The rendered video, not the plan, is what the viewer gets: VIVID-style review of the output.

    :param final_plan: The ``.final.edit_plan.json`` apply_cut wrote; ``.final.look.json`` keeps the answer.
    :param video: The rendered video.
    :param answer: Include one speech verdict per clip in playback order before accepting the render.
    :returns: "look" for frames, "answer" for missing details, "rejected" for speech conflicts,
        or "done" with the recorded answer and explicit acceptance state.
    """
    from clipflow.scenes import create_timed_frame_sheets

    final_plan = Path(final_plan)
    record = cut_artifact(final_plan, ".look.json")
    data = json.loads(final_plan.read_bytes())
    if answer is not None:
        issue = speech_review.final_problem(data, answer.get("speech"), expected_speech)
        if issue and (not answer.get("redo") or answer.get("speech") is not None):
            rejected = dict(status="rejected", problems=[issue], answer=answer, next="review and revise the cut")
            write_json_atomic(record, rejected)
            return rejected
        # Live 2026-12-10: the agent named its worst cut, then kept it with redo false and no reason.
        if str(answer.get("worst", "")).strip() and not answer.get("redo") and not str(answer.get("keep", "")).strip():
            return dict(status="answer", problems=[
                f"you named {answer['worst']} as the worst: fix it (redo: true), or say in keep why it stays"])
        write_json_atomic(record, dict(answer=answer, accepted=not answer.get("redo")), ensure_ascii=False)
        redo = bool(answer.get("redo"))
        return dict(status="done", accepted=not redo, answer=answer, next=(
            "change the moments with plan_song or the cut with try_cut, then check_cut and apply_cut again"
            if redo else "the edit is done"))
    marks = final_marks(data)
    sheets = create_timed_frame_sheets(str(video), [t for t, _ in marks], column_width=384, columns=4, per_sheet=16,
                                       labels=[label for _, label in marks])
    ask = (FINAL_ASK + "\nReview full playback with audio. Return speech per clip in order: "
           "none, synced, silent, wrong_speaker, desync or unknown.")
    origin = data.get("music_start", data["clips"][0]["timeline_start"])
    intervals = [[c["timeline_start"] - origin, c["timeline_end"] - origin] for c in data["clips"]]
    return dict(status="look", marks=[dict(time=round(t, 2), label=label) for t, label in marks],
                picture_review="Check the worst cut at speed. Fix a rushed action in try_cut before grading. "
                               "For distracting changes in brightness or color, compare analyze_color on both sides. "
                               "Use add_adjustment on the preview for a grade, optionally limited by segment_mask. "
                               "Review the resulting composition separately.",
                ask=ask, preview=str(video), preview_intervals=intervals, sheets=sheets)


def voiced_plan(plan: Path, catalog: PathLike) -> Tuple[Any, List[dict], List[str]]:
    """Return a try_cut plan with its lines isolated and placed, its voices and its open problems."""
    from clipflow.application.editing.voice_assets import prepare_assets
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.contracts.plan import DialogueOverlay, EditPlan
    from clipflow.dialogue.models import DialogueOption

    edit = EditPlan.model_validate_json(plan.read_text(encoding="utf-8"))
    voices_path = cut_artifact(plan, ".voices.json")
    voices = json.loads(voices_path.read_text(encoding="utf-8"))["voices"] if voices_path.is_file() else []
    if voices:
        video = edit.clips[0].asset_path
        source_id = fingerprint_source(video)
        with SourceCatalog(Path(catalog)) as database:
            analysis = load_transcript(database, source_id)
        options = [DialogueOption(
            cue_id=f"agent_{source_id[:16]}_{v['source_start']:.9f}_{v['source_end']:.9f}_{v.get('audio', 'isolated')}",
            source_id=source_id,
            text=v["text"], source_start=v["source_start"], source_end=v["source_end"], source_video_path=video,
            source_duration=analysis.duration if analysis is not None else v["source_end"], confidence=1.0,
        ) for v in voices]
        stems = prepare_assets(options, voices, plan.parent)
        edit = edit.model_copy(update={"dialogue_overlays": [
            DialogueOverlay(asset_path=stems[o.cue_id]["asset_path"], source_start=stems[o.cue_id]["source_start"],
                            source_end=stems[o.cue_id]["source_end"], timeline_start=v["at"], gain=v.get("gain", 0.75))
            for v, o in zip(voices, options)]})
        speech_review.check_stems(plan, voices, edit.dialogue_overlays)
    return edit, voices, open_cut_problems(plan)


def _cut_issues(plan: Path) -> List[Tuple[str, bool]]:
    """Pair each open issue with whether it requires a source range change."""
    check_path, seen_path = cut_artifact(plan, ".check.json"), cut_artifact(plan, ".seen.json")
    check = json.loads(check_path.read_text(encoding="utf-8")) if check_path.is_file() else {}
    seen = (json.loads(seen_path.read_text(encoding="utf-8"))["problems"] if seen_path.is_file()
            else ["not checked: call check_cut and answer it clip by clip"])
    problems = check.get("problems", [])
    if "range_indices" in check:
        required = set(check["range_indices"])
    else:
        # Saved checks predating range indices only have the original English diagnostic.
        required = {i for i, text in enumerate(problems) if "outside this chapter's planned range" in text}
    return [(text, i in required) for i, text in enumerate(problems)] + [(text, False) for text in seen]


def open_cut_problems(plan: Path) -> List[str]:
    """Return outstanding timing and review messages in their original order."""
    return [text for text, _ in _cut_issues(plan)]


def unresolved(plans: Sequence[Path], keep: Sequence[dict] = ()) -> List[str]:
    """Return chapter-numbered open problems of plans, minus those kept on purpose with a reason.

    :param keep: ``{"chapter", "problem", "why"}`` items; ``problem`` is the exact text and ``why`` must not be empty.
        A source range violation cannot be waived.
    """
    kept = {(int(k.get("chapter", 0)), k.get("problem")) for k in keep if str(k.get("why", "")).strip()}
    left = []
    for n, plan in enumerate(plans):
        left.extend(f"chapter {n}: {message}" for message in speech_review.blockers(plan))
        for problem, fixed_only in _cut_issues(plan):
            if (n, problem) not in kept or fixed_only:
                left.append(f"chapter {n}: {problem}" + (
                    " (cannot be kept: widen the chapter's source with plan_song)" if fixed_only else ""))
    return left


def apply_cut(plan: Union[PathLike, List[PathLike]], *, catalog: PathLike, source_effects: bool = True,
              output_dir: Optional[PathLike] = None, duck_db: Optional[float] = None) -> Dict[str, Any]:
    """Render tried cuts with their isolated lines and the source's effects; several plans become one song.

    :param plan: The ``.edit_plan.json`` of a try_cut, or chapter plans in song order; each plan's
        ``.voices.json`` and ``.check.json`` sit next to it.
    :param output_dir: Required for joined songs. A single plan defaults to its own directory.
    :param duck_db: How far the music dips under each line, 0 to -12 dB; ``None`` is -4.
    :returns: ``preview``, ``plan``, ``voices``, ``source_effects``, ``open_problems`` from the last tries
        (chapter-numbered when joined), ``notes`` on lines close to the music and ``seconds`` per stage.
    :raises ValueError: Not a try_cut plan, chapters that do not meet, an existing final video, or a line's
        voice that cannot be isolated.
    """
    import logging
    import subprocess
    import time

    from clipflow.application.editing.join import join_edit_plans, voice_join_problems
    from clipflow.rendering import render_preview
    from clipflow.rendering.voice_levels import DEFAULT_DUCK_DB, duck_gain, fit_voice_mix

    duck_db = DEFAULT_DUCK_DB if duck_db is None else float(duck_db)
    duck_gain(duck_db)  # refuse a bad dip before any work
    plans = [Path(p) for p in plan] if isinstance(plan, (list, tuple)) else [Path(plan)]
    if not plans or any(not p.name.endswith(".edit_plan.json") for p in plans):
        raise ValueError("Give the plan paths that try_cut returned")
    for chapter in plans:
        blocked = speech_review.blockers(chapter)
        if blocked:
            raise ValueError("; ".join(blocked))
    if len(plans) == 1:
        target = plans[0] if output_dir is None else Path(output_dir) / plans[0].name
        final = cut_artifact(target, ".final.mp4")
        final_plan = cut_artifact(target, ".final.edit_plan.json")
        effects_dir = target.parent / "effects"
    else:
        if output_dir is None:
            raise ValueError("Joining chapters needs an output directory")
        final, final_plan, effects_dir = (Path(output_dir) / "song.final.mp4", Path(output_dir) / "song.final.edit_plan.json",
                                          Path(output_dir) / "effects")
    if final.exists():
        raise ValueError(f"{final.name} exists; run try_cut again for a new cut")
    # Seconds per stage: live cut-3386 took ~3.5 min in the server against 80 s offline.
    seconds, clock = {}, time.monotonic()
    voiced = [voiced_plan(p, catalog) for p in plans]
    voices = [v for _, chapter_voices, _ in sorted(voiced, key=lambda item: item[0].music_start)
              for v in chapter_voices]
    if len(voiced) == 1:
        edit, problems = voiced[0][0], list(voiced[0][2])
    else:
        edits = [e for e, _, _ in voiced]
        edit = join_edit_plans(edits)
        problems = [f"chapter {k}: {p}" for k, (_, _, found) in enumerate(voiced) for p in found]
        problems += voice_join_problems(edits)
    notes = []
    if edit.dialogue_overlays:
        if len(edit.dialogue_overlays) != len(voices):
            raise ValueError("Voice selection count changed while joining chapters")
        edit = edit.model_copy(update={"dialogue_overlays": [
            o.model_copy(update={"music_duck": duck_gain(v.get("duck_db", duck_db))})
            for o, v in zip(edit.dialogue_overlays, voices)]})
        locked = [i for i, v in enumerate(voices) if "gain" in v]
        mix = fit_voice_mix(edit, None if any("duck_db" in v for v in voices) else duck_db,
                            **({"fixed_gains": locked} if locked else {}))
        if mix is not None:
            notes = mix["notes"]
            edit = edit.model_copy(update={"dialogue_overlays": [
                o.model_copy(update={"gain": g, "music_duck": d})
                for o, g, d in zip(edit.dialogue_overlays, mix["gains"], mix["ducks"])]})
    seconds["voices"], clock = round(time.monotonic() - clock, 1), time.monotonic()
    final.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(final_plan, edit.model_dump(mode="json"), ensure_ascii=False, overwrite=False)
    from clipflow.application.editing.motion_review import motion_review

    targets = {}
    if any(getattr(c, "time_map", None) is not None for c in edit.clips):
        offset = 0
        for path, (part, _, _) in sorted(zip(plans, voiced), key=lambda item: item[1][0].music_start):
            for event in (cut_chapter(path) or {}).get("events", []):
                targets[offset + event["clip"]] = event
            offset += len(part.clips)
    with motion_review(edit, targets=targets) as review_data:
        if any(c.time_map for c in edit.clips):
            from clipflow.rendering.renderer import render_reviewed_preview

            preview = Path(render_reviewed_preview(edit, str(final), speech_review.observations(plans)))
        else:
            preview = Path(render_preview(edit, str(final)))
    seconds["render"], clock = round(time.monotonic() - clock, 1), time.monotonic()
    effects = None
    scene_status = "disabled"
    if source_effects:
        from clipflow.application.editing.effects import add_source_effects
        from clipflow.bootstrap import create_effects_separator

        try:
            effects = add_source_effects(edit, preview, effects_dir, create_effects_separator())
            scene_status = "included" if effects is not None else "empty"
        except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
            # As in song.py: the video keeps music and voice.
            scene_status = "failed"
            logging.getLogger(__name__).warning("Source effects skipped: %s", error)
    seconds["effects"] = round(time.monotonic() - clock, 1)
    logging.getLogger(__name__).info("apply_cut seconds: %s", seconds)
    return dict(preview=str(preview), plan=str(final_plan), voices=[v["text"] for v in voices],
                scene_audio=dict(
                    status=scene_status,
                    path=str(effects) if effects is not None else None,
                    warning="Source effects failed and are missing from the preview."
                    if scene_status == "failed" else None,
                ),
                source_effects=effects is not None, open_problems=problems, notes=notes, seconds=seconds, **review_data)
