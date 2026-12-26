"""Lay selected shots and source events on a fixed song window."""

import hashlib
import json
import math
from pathlib import Path
from typing import Optional

from clipflow.core.contracts.media import CandidateSegment
from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.retiming import available_playback_duration, preview_frame
from clipflow.core.contracts.sound.music import MusicAnalysis
from clipflow.core.files import write_json_atomic
from clipflow.editing.cut.sequence_timing import time_ordered_sequence
from clipflow.editing.review.inspection_cache import cached_safe_spans
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.scenes.scene_inspection import inspect_visual_sources
from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION


def analyze_music_with_activity(*args, **kwargs):
    """Analyze the song, loading the audio libraries only when it is needed."""
    from clipflow.source.music.song_analysis import analyze_music_with_activity as fn
    return fn(*args, **kwargs)


def pin_music_window(audio, start: float, duration: float, music: Optional[MusicAnalysis] = None) -> MusicAnalysis:
    """Pin a whole-song analysis to `[start, start + duration]`; `None` measures `audio` first.

    Raises:
        ValueError: The window starts before 0 or ends after the song.
    """
    if music is None:
        music = analyze_music_with_activity(str(audio), target_window=max(15, duration)).music
    if type(start) not in (int, float) or not math.isfinite(start) or start < 0 or start + duration > music.duration + 1e-6:
        raise ValueError(
            f"Music window {start:g}-{start + duration:g} s must lie within the {music.duration:.2f} s song"
        )
    # Beats and onsets cover the whole song whatever window the analysis preferred.
    return music.model_copy(update=dict(best_start=start, best_end=min(start + duration, music.duration)))


def trim_safe_spans(safe: dict, shots: list) -> dict:
    """Cut each position's safe spans to its shot's `trim` (`[in, out]` source seconds), when it has one."""
    trimmed = dict(safe)
    for i, shot in enumerate(shots):
        if shot.get("trim"):
            a, b = shot["trim"]
            # The agent keeps only this part of the shot, e.g. without a caption at its start.
            trimmed[str(i)] = [(max(x, a), min(y, b)) for x, y in safe[str(i)] if min(y, b) - max(x, a) > 0]
    return trimmed


def repeats_keep_apart(shots: list) -> bool:
    """Return whether every repeated shot has a `trim` on each use and those trims do not overlap."""
    uses: dict = {}
    for shot in shots:
        uses.setdefault(shot["shot_id"], []).append(shot.get("trim"))
    for trims in uses.values():
        if len(trims) > 1:
            if any(t is None for t in trims):
                return False
            parts = sorted(trims)
            if any(b > c - 1 / 30 for (_, b), (c, _) in zip(parts, parts[1:])):
                return False
    return True


def _cut_locks(times, count: int, start: float, duration: float):
    """Convert ordered song-clock cuts to right-end locks without moving free neighbors."""
    if not isinstance(times, list) or len(times) != count - 1:
        raise ValueError(f"cut_times needs {count - 1} entries for {count} shots")
    locks: list[Optional[tuple[None, float]]] = []
    previous = start
    for i, value in enumerate(times):
        if value is None:
            locks.append(None)
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or not previous < value < start + duration:
            raise ValueError(f"cut_times[{i}] must be a finite song second "
                             f"strictly between {previous} and {start + duration}")
        locks.append((None, value))
        previous = value
    return [*locks, None]


def _indexed_shots(database: Path, report: dict, video) -> tuple[Path, list[CandidateSegment]]:
    """Match an assembly to the catalog: its source file and shots in order."""
    with SourceCatalog(database) as catalog:
        snapshot = catalog.get_source_analysis(report["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != report["analysis_id"]:
            raise ValueError("Sequence does not match the current indexed source")
        source = Path(video or snapshot["source_path"]).resolve()
        if fingerprint_source(source) != report["source_id"]:
            raise ValueError("Source changed since sequence planning")
        by_id = {s["shot_id"]: s for s in snapshot["shots"]}
        ids = [s["shot_id"] for s in report["shots"]]
        if len(ids) != len(set(ids)) and not repeats_keep_apart(report["shots"]):
            raise ValueError("Sequence shots must be distinct")
        candidates = []
        for shot in report["shots"]:
            candidate = CandidateSegment.model_validate(by_id[shot["shot_id"]]["candidate"])
            if [candidate.source_start, candidate.source_end] != [shot["source_start"], shot["source_end"]]:
                raise ValueError("Sequence ranges differ from the indexed source")
            candidates.append(candidate)
    return source, candidates


def _check_capacity(spans: list, speeds: list, minimum, duration: float):
    """Require room for the shortest hold in every shot and for the whole edit together."""
    capacities = [max((available_playback_duration(a, b, speed) for a, b in options), default=0)
                  for options, speed in zip(spans, speeds)]
    if (
        type(minimum) not in (int, float)
        or not math.isfinite(minimum)
        or minimum <= 0
        or any(c < minimum for c in capacities)
        or sum(capacities) + 1e-8 < duration
        or len(spans) * minimum > duration + 1e-8
    ):
        raise ValueError("Selected chapter source capacity cannot fit the target duration")


def time_sequence(
    sequence_path,
    audio_path,
    output_path,
    *,
    catalog_path,
    duration,
    music_window,
    video=None,
):
    """Publish the timed plan of an assembly with its diagnostics.

    Args:
        video: The source file to cut; by default the place it was last indexed from.
        music_window: Analysis from `pin_music_window`; the edit covers exactly its window.
    """
    sequence, audio, output = (Path(p).resolve() for p in (sequence_path, audio_path, output_path))
    database = Path(catalog_path).resolve()
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")
    plan_path = output.with_suffix(".edit_plan.json")
    timing_path = output.with_suffix(".timing.json")
    if output.suffix.lower() != ".mp4" or any(
        p.exists() or p.is_symlink() for p in (output, plan_path, timing_path)
    ):
        raise ValueError("Choose a new MP4 destination and unused timing/plan sidecars")
    raw = sequence.read_bytes()
    report = json.loads(raw)
    source, candidates = _indexed_shots(database, report, video)
    options = dict(chapter_indices=[shot["group"] for shot in report["shots"]], chapter_durations=report["group_seconds"],
                   min_hold=report["min_hold"], **{key: report[key] for key in ("speeds", "holds") if key in report})
    audio_hash = fingerprint_source(audio)
    safe = cached_safe_spans(candidates, report["source_id"], database.parent, scene_workers=None,
                             inspect=inspect_visual_sources)
    safe = trim_safe_spans(safe, report["shots"])
    spans = [safe[str(i)] for i in range(len(candidates))]
    _check_capacity(spans, options.get("speeds", [1.0] * len(candidates)), options["min_hold"], duration)
    if (
        Path(music_window.file_path).resolve() != audio
        or abs(music_window.best_end - music_window.best_start - duration) > 1e-6
    ):
        raise ValueError("A fixed music window needs the same audio at the edit duration")
    fixed_start = music_window.best_start
    if report.get("cut_times") is not None:
        options["locked_spans"] = _cut_locks(report["cut_times"], len(candidates), fixed_start, duration)
    timing = time_ordered_sequence(
        music_window,
        spans,
        duration=duration,
        fixed_start=fixed_start,
        **options,
    )
    plan = EditPlan(
        music_path=str(audio),
        music_start=timing["boundaries"][0],
        music_end=timing["boundaries"][-1],
        clips=[TimelineClip(asset_path=str(source), **p) for p in timing["placements"]],
    )
    if (
        fingerprint_source(source) != report["source_id"]
        or sequence.read_bytes() != raw
        or fingerprint_source(audio) != audio_hash
    ):
        raise ValueError("Source, audio or sequence changed while timing")
    diagnostics = dict(
        sequence_sha256=hashlib.sha256(raw).hexdigest(),
        source_id=report["source_id"],
        audio_sha256=audio_hash,
        safe_spans=safe,
        timing=timing,
        music_analysis=music_window.model_dump(),
        shots=report["shots"],
    )
    write_json_atomic(plan_path, plan.model_dump(), overwrite=False)
    write_json_atomic(timing_path, diagnostics, ensure_ascii=False, overwrite=False)
    return dict(
        status="planned",
        output=str(output),
        plan=str(plan_path),
        timing=str(timing_path),
        duration=plan.music_end - plan.music_start,
        clips=len(plan.clips),
    )


def _action_margins(clip, event, start, spans, first, stop, fps, origin, samples):
    """Check the requested source interval and suggest a feasible frame without moving it."""
    span = event["action_span"]
    i, source, target = event["clip"], event["source_event"], event["target_beat"]
    a, b = clip["timeline_start"], clip["timeline_end"]
    speed = clip.get("speed", 1.0)
    if speed <= 0:
        raise ValueError(f"clip {i}: action_span requires forward playback")
    length = clip["source_end"] - clip["source_start"]
    coverage = min(length, (stop - first) * speed / fps) if samples is None else length

    def fits(left):
        return (left <= span[0] + 1e-9 and left + coverage >= span[1] - 1e-9 and
                any(lo <= left and left + length <= hi - 1 / fps + 1e-9 for lo, hi in spans))

    if not fits(start):
        def feasible_times():
            for j in range(stop - first):
                at = origin + (first + j) / fps
                delta = j * speed / fps if samples is None else samples[j] - clip["source_start"]
                if a <= at < b and fits(source - delta):
                    yield at

        closest = min(feasible_times(), key=lambda t: abs(t - target), default=None)
        hint = ("no feasible frame" if closest is None else f"nearest feasible song second {closest:.9f}")
        raise ValueError(f"clip {i}: action_span does not fit the safe trim at this target, {hint}")
    return dict(source_margin_before=max(0.0, span[0] - start),
                source_margin_after=max(0.0, start + coverage - span[1]))


def align_events(clips: list[dict], events: list[dict], timing: dict, origin: float, ramps=None) -> tuple[list[dict], dict]:
    """Slide source trims to align requested events without moving cuts.

    Args:
        timing: Safe source spans and planning frame rate from the timed assembly.
        origin: Song second at preview frame zero.

    Returns:
        New clips and per-clip estimates on this chapter's preview frame grid.

    Raises:
        ValueError: A request is invalid or cannot fit its clip and safe source span.
    """
    fps = timing["timing"]["fps"]
    placed, reports = list(clips), {}
    for event in events:
        if not isinstance(event, dict) or set(event) - {"action_span"} != {"clip", "source_event", "target_beat"}:
            raise ValueError("each event needs clip, source_event and target_beat")
        i, source, target = event["clip"], event["source_event"], event["target_beat"]
        if type(i) is not int or not 0 <= i < len(clips):
            raise ValueError(f"event clip must be an index from 0 to {len(clips) - 1}")
        if i in reports:
            raise ValueError(f"clip {i}: give only one event")
        if any(type(t) not in (int, float) or t < 0 or not math.isfinite(t) for t in (source, target)):
            raise ValueError(f"clip {i}: event times must be finite nonnegative seconds")
        if "action_span" in event:
            span = event["action_span"]
            if (not isinstance(span, list) or len(span) != 2
                    or any(type(t) not in (int, float) or not math.isfinite(t) for t in span)
                    or not 0 <= span[0] <= source < span[1]):
                raise ValueError(f"clip {i}: action_span needs [start, end) containing source_event in source seconds")

        clip = clips[i]
        a, b = clip["timeline_start"], clip["timeline_end"]
        if not a <= target < b:
            raise ValueError(f"clip {i}: target_beat must be in song interval [{a:.6f}, {b:.6f})")
        first, stop = preview_frame(a, origin, fps), preview_frame(b, origin, fps)
        frame = preview_frame(target, origin, fps)
        if not first <= frame < stop:
            raise ValueError(f"clip {i}: target rounds outside the clip, choose an earlier beat")
        speed = clip.get("speed", 1.0)
        offset = (frame - first) * speed / fps
        samples = None
        if ramps and i in ramps:
            from clipflow.editing.cut.speed_policy import ramp_map

            curve = ramp_map(clip, ramps[i])
            samples = curve.sample_frames(stop - first)
            offset = samples[frame - first] - clip["source_start"]
        start = source - offset
        end = start + (clip["source_end"] - clip["source_start"])
        spans = timing["safe_spans"][str(i)]
        extra = {}
        if "action_span" in event:
            extra = _action_margins(clip, event, start, spans, first, stop, fps, origin, samples)
        if not (start <= source < end and any(
            lo <= start and end <= hi - 1 / fps + 1e-9 for lo, hi in spans
        )):
            raise ValueError(
                f"clip {i}: event needs source [{start:.6f}, {end:.6f}) plus one frame of margin "
                f"inside {spans}. Widen the trim, shorten the hold or change the target"
            )
        placed[i] = dict(clip, source_start=start, source_end=end)
        planned = origin + frame / fps
        reports[i] = dict(event, **extra, preview_frame=frame, fps=fps, planned_song_time=round(planned, 6),
                          offset_ms=round((planned - target) * 1000, 3))
    return placed, reports
