"""Agent Cut's looks at the source: shot lists, frame sheets, single shots and measurements."""

import functools
import math
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from clipflow.core import processes
from clipflow.source.dialogue.transcript_search import source_speech_fraction


def inspect_motion_window(path: str, start: float, end: float, *, include_repeats: bool = False,
                          observe_frame=None) -> dict:
    """Estimate distinct pictures per second and visual phases on the source clock.

    Args:
        observe_frame: Receives each source second and its full decoded frame.
    """
    import cv2

    from clipflow.source.scenes.repeated_frames import inspect_repeated_frames

    previous = None
    changes: list[tuple[float, float]] = []

    def observe(timestamp, thumb):
        nonlocal previous
        if previous is not None:
            changes.append((timestamp, float(cv2.absdiff(previous, thumb).mean())))
        previous = thumb

    report = inspect_repeated_frames(path, start, end - min(1e-6, (end - start) / 2), observe=observe,
                                     **({"observe_frame": observe_frame} if observe_frame else {}))
    distinct = report["frames_checked"] - report["candidate_repeats"]
    peaks: list[dict] = []
    for i in sorted(range(len(changes)), key=lambda j: -changes[j][1]):
        t, value = changes[i]
        if value <= 0.5 or any(abs(t - peak["source_event"]) < 0.25 for peak in peaks):
            continue
        a = b = i
        while a and changes[a - 1][1] >= value / 2:
            a -= 1
        while b + 1 < len(changes) and changes[b + 1][1] >= value / 2:
            b += 1
        peaks.append(dict(source_event=round(t, 6), change=round(value, 2),
                          phase=[round(changes[a][0], 6), round(changes[b][0], 6)]))
        if len(peaks) == 5:
            break
    return dict(**({"repeated_frames": report} if include_repeats else {}),
                estimated_unique_fps=round(distinct / (end - start), 2),
                repeats=report["candidate_repeats"], peaks=peaks,
                note="Visual changes can include cuts or flashes. Verify the action in frames.")


PathLike = Union[Path, str]


# Shots on one look; past it the list is thinned and the agent zooms into a narrower range.
LOOK_SHOTS = 48
SHEET_FRAMES = 16
CUT_SHEET_CLIPS = 10
SHOT_ID_CHARS = 12


def transcript_snapshot(database: Any, source_id: str) -> Tuple[Optional[str], Optional[Any]]:
    """Read the transcript and its identifier from the same revision."""
    from clipflow.source.dialogue.transcript_store import get_transcript, latest_transcript_id

    transcript_id = latest_transcript_id(database.connection, source_id)
    analysis = None if transcript_id is None else get_transcript(database.connection, transcript_id)
    return transcript_id, analysis


inspection_state: ContextVar[Optional[Callable]] = ContextVar("source_inspection", default=None)


@contextmanager
def inspection_batch(*, shots: bool):
    """Share a single immutable source revision across sequential windows in one request."""
    from clipflow.source.catalog.catalog_cache import source_signature

    signatures: dict[str, tuple] = {}

    @functools.lru_cache(maxsize=1)
    def read(video, catalog):
        from clipflow.editing.dialogue.dialogue_timing import spoken_spans
        from clipflow.source.catalog.catalog_cache import fingerprint_source
        from clipflow.source.catalog.catalog_store import SourceCatalog
        from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

        signatures.setdefault(video, source_signature(video))
        source_id = fingerprint_source(video)
        with SourceCatalog(Path(catalog)) as database:
            snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION) if shots else None
            if shots and snapshot is None:
                raise ValueError(f"{Path(video).name} has no analysed shots; call prepare_source first")
            revision, analysis = transcript_snapshot(database, source_id)
        speech = spoken_spans(analysis.model_dump(mode="json")) if shots and analysis is not None else None
        return source_id, snapshot, revision, analysis, speech

    token = inspection_state.set(read)
    try:
        yield
        if any(source_signature(path) != signature for path, signature in signatures.items()):
            raise ValueError("Source changed during inspection; inspect it again")
    finally:
        inspection_state.reset(token)
        read.cache_clear()


def load_transcript(database: Any, source_id: str) -> Optional[Any]:
    """Return the latest stored `SpeechAnalysis` of a source, or `None`."""
    return transcript_snapshot(database, source_id)[1]


def source_speech(database: Any, source_id: str) -> Optional[List[Tuple[float, float]]]:
    """Return spoken spans of the latest stored transcript (word times, broken segments dropped), or None."""
    from clipflow.editing.dialogue.dialogue_timing import spoken_spans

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
    run = processes.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path,
         "-map", "0:a:0", "-vn", "-ac", "1",
         "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True,
    )
    if run.returncode != 0:
        from clipflow.source.inventory import probe_video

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

    One source went silent from 117 s to its end; its talking shots had no transcript there,
    passed every silent-mouth check and became an edit of mouths talking with no voice.

    Returns:
        Finite source intervals in seconds, the video duration for a missing audio track, or an empty list if
        no silence could be established.
    """
    try:
        stat = Path(video).stat()
    except OSError:
        return []
    return list(_muted_spans(str(Path(video).resolve()), (stat.st_mtime_ns, stat.st_size)))


def muted_share(start: float, end: float, muted: List[Tuple[float, float]]) -> float:
    """Return the share of `[start, end)` that falls in muted spans."""
    if end <= start:
        return 0.0
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in muted) / (end - start)


def muted_text(start: float, end: float, muted: List[Tuple[float, float]]) -> str:
    """Name the muted span that overlaps `[start, end)` most, as `a-b s`."""
    a, b = max(muted, key=lambda s: min(end, s[1]) - max(start, s[0]))
    return f"{a:.1f}-{b:.1f} s"


MUTED_NOTE = "check for visible speech without a voice; silent visuals can be used with music"


def shots_in_range(snapshot: dict, start: float, end: float) -> List[dict]:
    """Return every shot overlapping `[start, end)` in source order."""
    return sorted(
        (s for s in snapshot["shots"] if s["candidate"]["source_end"] > start and s["candidate"]["source_start"] < end),
        key=lambda s: s["candidate"]["source_start"],
    )


def overview_shots(found: List[dict]) -> Tuple[List[dict], bool]:
    """Sample the ordered range evenly and indicate whether shots were omitted."""
    if len(found) <= LOOK_SHOTS:
        return found, False
    step = len(found) / LOOK_SHOTS
    return [found[int(i * step)] for i in range(LOOK_SHOTS)], True


def frame_sheets(spans: List[Tuple[str, float, float]]) -> List[bytes]:
    """Return JPEG sheets of the middle frame of each `(file, start, end)` span; SCENE n is its index."""
    from clipflow.core.contracts.media import CandidateSegment
    from clipflow.source.scenes.cards import compose_batch_sheet, create_frame_cards

    if not spans:
        return []
    cards = create_frame_cards([
        CandidateSegment(asset_id="look", file_path=path, source_start=a, source_end=b) for path, a, b in spans
    ])
    return [compose_batch_sheet(cards[i : i + SHEET_FRAMES]) for i in range(0, len(cards), SHEET_FRAMES)]


def cut_sheets(spans: List[Tuple[str, float, float]]) -> List[bytes]:
    """Return JPEG sheets with the start, middle and end frame of each `(file, start, end)` clip; SCENE n is clip n."""
    from clipflow.core.contracts.media import CandidateSegment
    from clipflow.source.scenes.cards import compose_batch_sheet, create_scene_cards

    def times(candidate, fps):
        # One middle frame hid clips that show the subject only partly or only at one end.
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
    """Group shots left out of a thinned look into `{start, end, shots}` runs between the shown ones."""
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

    Args:
        start: Source second where the range starts; `end` is in source seconds too.
        page: Show the range's shots page by page, `LOOK_SHOTS` each in source order with all three frames,
            instead of the thinned overview; `pages` says how many there are.
        include_frames: False skips JPEG generation and returns null `frames` and empty `sheets`.

    Returns:
        `shots` (`scene` is the SCENE number on the sheets), `thinned`, `skipped` (runs a thinned look
        left out), `page`, `pages`, `speech_known`, `muted` (source spans with no sound at all; their
        shots carry `no_sound` for review), `frames` (each shot's middle frame when thinned, else its
        start, middle and end) and `sheets` as JPEG bytes. Each shot's `peak_motion_time` is a
        source-second hint that may be a fallback when `motion_sample_count` is zero.

    Raises:
        ValueError: The video is not indexed, the range is empty or the page is outside it.
    """
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    if not end > start:
        raise ValueError("end must be after start")
    batch = inspection_state.get()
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
    # Thinning hid which shots were left out; skipped names them, page shows them.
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
        spans = [(str(video), s["candidate"]["source_start"], s["candidate"]["source_end"])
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
LOOK_SHOT_SIZES: dict[str, dict[str, Any]] = {"strip": dict(column_width=208, columns=4, per_sheet=4, header_height=20),
                   "small": dict(column_width=384, columns=4, per_sheet=16),
                   "large": dict(column_width=640, columns=2, per_sheet=4)}


def shot_frame_times(start: float, end: float, frames: int) -> List[float]:
    """Return `frames` evenly spaced times from the first to the last frame of `[start, end)`."""
    # 0.05 s is more than one frame at 24-30 fps, so the last time never rounds onto the next shot's first frame.
    last = max(start, end - 0.05)
    return [round(start + (last - start) * k / (frames - 1), 3) for k in range(frames)]


def shared_sheet(strips: Sequence[bytes]) -> bytes:
    """Stack one `strip` look per shot into a single JPEG, in the given order."""
    import cv2
    import numpy as np

    rows: list[Any] = [cv2.imdecode(np.frombuffer(strip, np.uint8), cv2.IMREAD_COLOR) for strip in strips]
    width = max(row.shape[1] for row in rows)
    rows = [cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT) for row in rows]
    ok, encoded = cv2.imencode(".jpg", cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode the shared sheet")
    return encoded.tobytes()


def _check_look(frames: int, size: str, crop: Optional[Sequence[float]]):
    if type(frames) is not int or not LOOK_SHOT_FRAMES[0] <= frames <= LOOK_SHOT_FRAMES[1]:
        raise ValueError(f"frames must be a whole number from {LOOK_SHOT_FRAMES[0]} to {LOOK_SHOT_FRAMES[1]}")
    if size not in LOOK_SHOT_SIZES:
        raise ValueError(f"size must be one of {', '.join(LOOK_SHOT_SIZES)}")
    if crop is not None and (
            len(crop) != 4 or any(type(v) not in (int, float) for v in crop)
            or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1)
            or crop[2] - crop[0] < 0.1 or crop[3] - crop[1] < 0.1):
        raise ValueError("crop must be [x0, y0, x1, y1] fractions from 0 to 1, each side at least 0.1")


def _measure_range(path: str, start: float, end: float, times: Sequence[float], motion: bool, repeats: bool):
    """Measure motion and repeated pictures when asked, in one decode.

    Returns:
        Report fields, the inner-cut scan or `None`, and the frames at `times` met on the way.
    """
    from clipflow.source.scenes.cards import InnerCutScan, source_rate

    extra = {}
    scan = InnerCutScan() if motion else None
    decoded: dict[int, Any] = {}
    if motion:
        # One decode serves motion, repeats, inner cuts and the pictures shown.
        rate = source_rate(path)
        shown = {round(t * rate) for t in times}

        def observe(timestamp, frame):
            scan.add(timestamp, frame)
            if round(timestamp * rate) in shown:
                decoded.setdefault(round(timestamp * rate), frame)

        extra["motion"] = inspect_motion_window(path, start, end, include_repeats=repeats,
                                                observe_frame=observe)
        if repeats:
            extra["repeated_frames"] = extra["motion"].pop("repeated_frames")
    elif repeats:
        from clipflow.source.scenes.repeated_frames import inspect_repeated_frames

        extra["repeated_frames"] = inspect_repeated_frames(path, start, end)
    return extra, scan, decoded


def _look_advice(cuts: list, spoken: list) -> dict:
    """Suggest what to check next on this shot."""
    review = {}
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
    return review


def look_shot(video: PathLike, *, catalog: PathLike, shot: Optional[str] = None, start: Optional[float] = None,
              end: Optional[float] = None, frames: int = 8, size: str = "large",
              crop: Optional[Sequence[float]] = None, inspect_repeats: bool = False, inspect_motion: bool = False) -> Dict[str, Any]:
    """Show frames of one shot or source range with their exact times, optionally larger or cropped.

    Trims were guessed from START/MIDDLE/END frames without times, and a character
    flashing 0.3 s before a shot's end never showed.

    Args:
        crop: `[x0, y0, x1, y1]` fractions of the frame to keep and enlarge, each side at least 0.1.
        inspect_motion: Include source-clock change peaks and estimated distinct picture rate.
        inspect_repeats: Compare consecutive full frames over up to 30 source seconds.

    Returns:
        `shot` (its id or None), `range`, `frames` as `{frame, time}`, `cuts` (source times where
        the picture changes at once inside the range, a hint for trims), `speech` (share of the range where
        someone talks), `lines` spoken in it (find_lines indexes), `ask` and `sheets`.
        `motion_samples` gives full-frame [source second, intensity 0–1] rows in time order, or an empty
        list when no measurements fall in the range.

    Raises:
        ValueError: Neither or both of shot and range, an unknown shot, a range over 30 s, or bad frames, size
            or crop.
    """
    from clipflow.editing.cut.free_cut import resolve_shot_ids
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.scenes.cards import create_timed_frame_sheets, find_inner_cuts
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    if (shot is None) == (start is None or end is None):
        raise ValueError("give either shot or start and end")
    _check_look(frames, size, crop)
    batch = inspection_state.get()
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
        sid, path = found["shot_id"], str(video)
        start, end = found["candidate"]["source_start"], found["candidate"]["source_end"]
    else:
        assert start is not None and end is not None  # Checked together with `shot` above.
        sid, path = None, str(video)
        start, end = float(start), float(end)
        if not 0 <= start < end or end - start > LOOK_SHOT_SECONDS:
            raise ValueError(f"start and end must be an increasing range of at most {LOOK_SHOT_SECONDS:g} s")
    times = shot_frame_times(start, end, frames)
    extra, scan, decoded = _measure_range(path, start, end, times, inspect_motion, inspect_repeats)
    from clipflow.editing.review.video_inspection import sample_review

    stats: list[dict] = []
    sheets = create_timed_frame_sheets(path, times, crop=list(crop) if crop else None,
                                       sample_stats=stats, decoded=decoded, **LOOK_SHOT_SIZES[size])
    if not crop:
        extra.update(sample_review(stats, times))
    # On a fast AMV one detected shot held three pictures; the agent trimmed by guess.
    cuts = scan.cuts(start, end) if scan is not None else find_inner_cuts(path, start, end)
    # Talking shots were picked with no line and stayed silent mouths; show it while choosing.
    spoken = [dict(line=n, text=s.text.strip()) for n, s in enumerate(analysis.segments if analysis else [])
              if s.text.strip() and s.end > start and s.start < end]
    muted = muted_spans(video)
    silent = muted_share(start, end, muted)
    extra.setdefault("picture_review", {}).update(_look_advice(cuts, spoken))
    return dict(shot=sid[:SHOT_ID_CHARS] if sid else None, range=[round(start, 3), round(end, 3)],
                frames=[dict(frame=k, time=t) for k, t in enumerate(times)], cuts=cuts,
                motion_samples=_motion_rows([found] if shot is not None else snapshot["shots"], start, end),
                speech=round(source_speech_fraction(start, end, speech), 2) if speech and silent < MUTED_SHARE
                else None, lines=spoken,
                ask=f"no sound here ({muted_text(start, end, muted)}): {MUTED_NOTE}" if silent >= MUTED_SHARE
                else LOOK_SHOT_ASK, sheets=sheets, **extra)


def manual_audio(video, selections):
    """Provide source bounds without requiring transcript generation for manual excerpts."""
    from clipflow.core.contracts.sound.speech import SpeechAnalysis
    from clipflow.source.inventory import probe_video

    if not selections or not all(isinstance(row, dict) and "source" in row for row in selections):
        raise ValueError(f"{Path(video).name} has no transcript; use source bounds or call prepare_source first")
    return SpeechAnalysis(file_path=str(video), duration=probe_video(Path(video))["duration_seconds"], segments=[])


LOOK_SHOT_ASK = ("to plan this shot, add it to plan_song as a moment: saw = who is in frame, close/medium/wide, "
                 "a face or a back, in the first and the last frame; role = what it does in the story")
