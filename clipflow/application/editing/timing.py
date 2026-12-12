"""Inspect a grounded sequence, time it locally and optionally render its preview."""

import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional

from clipflow.application.editing.cache import cached_catalog_request
from clipflow.application.editing.inspection_cache import cached_safe_spans
from clipflow.application.editing.validation import timed_assembly_options
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.music import MusicAnalysis
from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.contracts.retiming import available_playback_duration
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.music import load_music_observation
from clipflow.planning import music_cut_points, offbeat_cut_options, plan_music_pacing, time_ordered_sequence
from clipflow.planning.sequence_timing import place_where_visible
from clipflow.rendering import render_preview
from clipflow.scenes import inspect_visual_sources


def analyze_music_with_activity(*args, **kwargs):
    from clipflow.music import analyze_music_with_activity as fn
    return fn(*args, **kwargs)


def fixed_music_window(audio, start: float, duration: float) -> MusicAnalysis:
    """Measure the whole song and pin its window to ``[start, start + duration]`` on the song clock.

    :raises ValueError: The window starts before 0 or ends after the song.
    """
    return pin_music_window(audio, start, duration)


def pin_music_window(audio, start: float, duration: float, music: Optional[MusicAnalysis] = None) -> MusicAnalysis:
    """Pin a whole-song analysis to ``[start, start + duration]``; ``None`` measures ``audio`` first.

    :raises ValueError: The window starts before 0 or ends after the song.
    """
    if music is None:
        music = analyze_music_with_activity(str(audio), target_window=max(15, duration)).music
    if type(start) not in (int, float) or not math.isfinite(start) or start < 0 or start + duration > music.duration + 1e-6:
        raise ValueError(
            f"Music window {start:g}-{start + duration:g} s must lie within the {music.duration:.2f} s song"
        )
    # Beats and onsets cover the whole song whatever window the analysis preferred.
    return music.model_copy(update=dict(best_start=start, best_end=min(start + duration, music.duration)))


def check_music_windows(audio, windows) -> None:
    """Fail before any chapter request when a ``(start, duration)`` window leaves the song.

    :raises ValueError: The first window that starts before 0 or ends after the song.
    """
    song = analyze_music_with_activity(str(audio), target_window=15).music.duration
    for start, duration in windows:
        if start < 0 or start + duration > song + 1e-6:
            raise ValueError(f"Music window {start:g}-{start + duration:g} s must lie within the {song:.2f} s song")


def best_music_window(audio, duration: float) -> Optional[MusicAnalysis]:
    """Return the song window unpinned timing would use, or ``None`` when it could still slide.

    Timing searches a ``max(15, duration)`` s window; from 15 s on it is exactly the edit, so pinning it
    early changes no timing and lets assembly choose shots that land on its beats.
    """
    if duration < 15:
        return None
    music = analyze_music_with_activity(str(audio), target_window=duration).music
    return music.model_copy(update=dict(best_end=min(music.best_start + duration, music.duration)))


def cached_sequence_pacing(
    root, provider, music, interpretation_path, brief, *, max_shot_duration, scene_count
):
    """Load validated existing audio evidence and cache at most two pacing requests."""
    path = Path(interpretation_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    identity = saved["identity"]
    if identity["requested_start"] > music.best_start or identity["requested_end"] < music.best_end:
        raise ValueError("Cached audio interpretation does not cover the comparison window")

    interpretation = load_music_observation(music.file_path, saved)
    if interpretation is None:
        raise ValueError("A valid cached audio interpretation for this track is required")
    stages = []

    class CachedProvider:
        def generate(self, request, repair_hint=None):
            if repair_hint:
                request = replace(
                    request, system_prompt=request.system_prompt + "\nRepair guidance: " + repair_hint
                )
            raw, metadata = cached_catalog_request(root, request, provider, "sequence-pacing")
            stages.append(metadata)
            return raw

    grid = plan_music_pacing(
        CachedProvider(),
        music,
        interpretation.model_dump(mode="json"),
        brief,
        max_shot_duration=max_shot_duration,
        scene_count=scene_count,
    )
    return grid, dict(
        requests=stages,
        model_dispatches=sum(s["model_dispatches"] for s in stages),
        interpretation=interpretation.model_dump(mode="json"),
    )


def trim_safe_spans(safe: dict, shots: list) -> dict:
    """Cut each position's safe spans to its shot's ``trim`` (``[in, out]`` source seconds), when it has one."""
    trimmed = dict(safe)
    for i, shot in enumerate(shots):
        if shot.get("trim"):
            a, b = shot["trim"]
            # The agent keeps only this part of the shot, e.g. without a caption at its start.
            trimmed[str(i)] = [(max(x, a), min(y, b)) for x, y in safe[str(i)] if min(y, b) - max(x, a) > 0]
    return trimmed


def repeats_keep_apart(shots: list) -> bool:
    """Return whether every repeated shot has a ``trim`` on each use and those trims do not overlap."""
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


def _cut_locks(times, count: int, start: Optional[float], duration: float):
    """Convert ordered song-clock cuts to right-end locks without moving free neighbors."""
    if start is None:
        raise ValueError("cut_times need a fixed music window")
    if not isinstance(times, list) or len(times) != count - 1:
        raise ValueError(f"cut_times needs {count - 1} entries for {count} shots")
    locks, previous = [], start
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


def time_sequence(
    sequence_path,
    audio_path,
    output_path,
    *,
    catalog_path=".clipflow-library/catalog.sqlite3",
    duration=8,
    render=False,
    pacing_provider=None,
    reference_timing_path=None,
    interpretation_path=None,
    music_window=None,
):
    """Publish safe timing diagnostics, optionally using explicitly enabled adaptive pacing.

    :param music_window: Analysis from ``fixed_music_window``; the edit then covers exactly its window.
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
    assembled = report.get("status") == "assembled_untimed"
    if (not assembled and (report.get("status") != "ready" or not report.get("retrieval"))) or not report.get(
        "shots"
    ):
        raise ValueError("Timing needs a ready retrieved sequence or a selected chapter assembly")
    chapter_options = {}
    with SourceCatalog(database) as catalog:
        snapshot = catalog.get_source_analysis(report["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != report["analysis_id"]:
            raise ValueError("Sequence does not match the current indexed source")
        source = Path(snapshot["source_path"])
        if fingerprint_source(source) != report["source_id"]:
            raise ValueError("Source changed since sequence planning")
        by_id = {s["shot_id"]: s for s in snapshot["shots"]}
        if assembled:
            chapter_options = timed_assembly_options(report, set(by_id), duration)
        ids = [s["shot_id"] for s in report["shots"]]
        if len(ids) != len(set(ids)) and not repeats_keep_apart(report["shots"]):
            raise ValueError("Sequence shots must be distinct")
        candidates = []
        for i, shot in enumerate(report["shots"]):
            if shot["part_index"] != i or shot["shot_id"] not in report["parts"][i]["allowed_shot_ids"]:
                raise ValueError("Sequence position lacks verified eligibility")
            candidate = CandidateSegment.model_validate(by_id[shot["shot_id"]]["candidate"])
            if [candidate.source_start, candidate.source_end] != [shot["source_start"], shot["source_end"]]:
                raise ValueError("Sequence ranges differ from the indexed source")
            candidates.append(candidate)
    audio_hash = fingerprint_source(audio)
    safe = cached_safe_spans(candidates, report["source_id"], database.parent, scene_workers=1,
                             inspect=inspect_visual_sources)
    safe = trim_safe_spans(safe, report["shots"])
    speeds = chapter_options.get("speeds", [1.0] * len(candidates))

    def capacity(i):
        return max((available_playback_duration(a, b, speeds[i]) for a, b in safe[str(i)]), default=0)

    if assembled:
        minimum = chapter_options["min_hold"]
        capacities = [capacity(i) for i in range(len(candidates))]
        if (
            type(minimum) not in (int, float)
            or not math.isfinite(minimum)
            or minimum <= 0
            or any(c < minimum for c in capacities)
            or sum(capacities) + 1e-8 < duration
            or len(candidates) * minimum > duration + 1e-8
        ):
            raise ValueError("Selected chapter source capacity cannot fit the target duration")
    fixed_start = None
    if reference_timing_path is not None:
        reference = json.loads(Path(reference_timing_path).read_text(encoding="utf-8"))
        if (
            reference["sequence_sha256"] != hashlib.sha256(raw).hexdigest()
            or reference["audio_sha256"] != audio_hash
            or reference["source_id"] != report["source_id"]
        ):
            raise ValueError("Comparison reference must use the same sequence, source and audio")
        first, last = reference["timing"]["boundaries"][0], reference["timing"]["boundaries"][-1]
        if abs(last - first - duration) > 1e-8:
            raise ValueError("Comparison reference must have the requested duration")
        music = MusicAnalysis.model_validate(
            dict(reference["music_analysis"], file_path=str(audio), best_start=first, best_end=last)
        )
        if last > music.duration + 1e-6:
            raise ValueError("Comparison window exceeds the music duration")
        fixed_start = first
    elif music_window is not None:
        if (
            pacing_provider is not None
            or Path(music_window.file_path).resolve() != audio
            or abs(music_window.best_end - music_window.best_start - duration) > 1e-6
        ):
            raise ValueError("A fixed music window needs plain timing of the same audio at the edit duration")
        music, fixed_start = music_window, music_window.best_start
    else:
        music = analyze_music_with_activity(str(audio), target_window=max(15, duration)).music
        if pacing_provider is not None:
            music = music.model_copy(update={"best_end": music.best_start + duration})
            if music.best_end > music.duration:
                raise ValueError("Adaptive window exceeds the music duration")
            fixed_start = music.best_start
    pacing_audit = None
    pacing_spans = ()
    if pacing_provider is not None:
        if interpretation_path is None:
            raise ValueError("Adaptive timing requires a cached music interpretation")

        max_hold = max(capacity(i) for i in range(len(candidates)))
        brief = (
            report["theme"]
            + "\nOrdered visual needs and safe capacities:\n"
            + json.dumps(
                [
                    dict(
                        purpose=p["purpose"],
                        max_hold=capacity(i),
                    )
                    for i, p in enumerate(report["parts"])
                ]
            )
        )
        grid, pacing_audit = cached_sequence_pacing(
            database.parent,
            pacing_provider,
            music,
            interpretation_path,
            brief,
            max_shot_duration=max_hold,
            scene_count=len(candidates),
        )
        pacing_spans = grid.pacing_spans
        pacing_audit["proposed_grid"] = [p.model_dump() for p in grid.points]
        pacing_audit["spans"] = [asdict(s) for s in pacing_spans]
    if report.get("cut_times") is not None:
        chapter_options["locked_spans"] = _cut_locks(report["cut_times"], len(candidates), fixed_start, duration)
    offbeat = {}
    if report.get("offbeat_fallback") is True:
        if music_window is None:
            raise ValueError("Off-beat cuts need the fixed music window they were planned for")
        offbeat = offbeat_cut_options(music, fixed_start, fixed_start + duration)
    timing = time_ordered_sequence(
        music,
        [safe[str(i)] for i in range(len(candidates))],
        duration=duration,
        pacing_spans=pacing_spans,
        fixed_start=fixed_start,
        **chapter_options,
        **offbeat,
    )
    timing = place_where_visible(
        timing,
        [safe[str(i)] for i in range(len(candidates))],
        [s.get("visible", "throughout") for s in report["shots"]],
    )
    if offbeat:
        # Cuts the audience may see off the music; review these first.
        events = set(music_cut_points(music, fixed_start, fixed_start + duration))
        timing["offbeat_cuts"] = [t for t in timing["boundaries"][1:-1] if t not in events]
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
        music_analysis=music.model_dump(),
        shots=report["shots"],
        model_dispatches=pacing_audit["model_dispatches"] if pacing_audit else 0,
        **({"adaptive_pacing": pacing_audit} if pacing_audit else {}),
        limitations=[
            "Trimmed subranges have not been rechecked for semantic action coverage.",
            "Pacing intentions may be adjusted to preserve shot count, source capacities and minimum holds."
            if pacing_audit
            else "Prototype balances holds and measured accents; no new audio-model interpretation or pacing plan.",
        ],
    )
    if assembled:
        diagnostics["chapter_outline"] = report["chapters"]
        diagnostics["chapter_timing"] = timing["chapters"]
    if any(s.get("ramp") for s in report["shots"]):
        from clipflow.application.editing.retiming import apply_ramps
        from clipflow.contracts.retiming import Ramp

        plan = apply_ramps(plan, [Ramp.model_validate(s["ramp"]) if s.get("ramp") else None
                                  for s in report["shots"]])
    write_json_atomic(plan_path, plan.model_dump(), overwrite=False)
    write_json_atomic(timing_path, diagnostics, ensure_ascii=False, overwrite=False)
    if render:
        render_preview(plan, str(output))
    return dict(
        status="rendered" if render else "planned",
        output=str(output),
        plan=str(plan_path),
        timing=str(timing_path),
        duration=plan.music_end - plan.music_start,
        clips=len(plan.clips),
        model_dispatches=diagnostics["model_dispatches"],
    )
