"""Validate agent-chosen shots and lay them on the music as a free edit."""

import hashlib
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from clipflow.core.contracts.media import CandidateSegment
from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.retiming import available_playback_duration, preview_frame
from clipflow.core.contracts.sound.music import MusicAnalysis
from clipflow.core.files import write_json_atomic
from clipflow.editing.cut.sequence_timing import (
    MAX_SHOTS,
    MAX_SHOTS_PER_GROUP,
    cut_min_hold,
    repeat_problem,
    time_ordered_sequence,
)

MUSIC_FORMAT = 1
PathLike = Union[Path, str]


def load_music(path: PathLike, audio: PathLike) -> MusicAnalysis:
    """Read `music.json` made for `audio`.

    Raises:
        ValueError: Another kind of file, or the analysis of a different song.
    """
    # Imported per call like agent_cut, so both sides of the check use the same function.
    from clipflow.source.catalog.catalog_cache import fingerprint_source

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "music" or data.get("format") != MUSIC_FORMAT:
        raise ValueError(f"{Path(path).name} is not a music.json file")
    if data.get("audio_sha256") != fingerprint_source(audio):
        raise ValueError(f"{Path(path).name} analyses a different song than {Path(audio).name}")
    return MusicAnalysis.model_validate(data["music"])


def resolve_shot_ids(snapshot: dict, shots: List[str], allow_repeats: bool = False) -> List[dict]:
    """Return the snapshot shots named by full ids or unique prefixes of 8+ characters, in order.

    Args:
        allow_repeats: Keep a repeated id; the caller checks that its uses keep different parts.

    Raises:
        ValueError: An unknown, ambiguous or too short id, a repeated one unless allowed, or too many shots
            for one timing.
    """
    if len(shots) > MAX_SHOTS:
        raise ValueError(f"At most {MAX_SHOTS} shots; got {len(shots)}")
    picked = []
    for wanted in shots:
        wanted = str(wanted).strip()
        if len(wanted) < 8:
            raise ValueError(f"Shot id {wanted!r} is too short; give at least 8 characters")
        found = [s for s in snapshot["shots"] if s["shot_id"].startswith(wanted)]
        if len(found) != 1:
            raise ValueError(f"Shot {wanted} is {'ambiguous' if found else 'not in this video'}")
        if not allow_repeats and found[0] in picked:
            raise ValueError(f"Shot {wanted} is used twice")
        picked.append(found[0])
    return picked


def trim_range(shot: dict, trim: Optional[Sequence[float]]) -> Tuple[float, float]:
    """Return the source range of a shot the agent kept, its whole shot when `trim` is None.

    Raises:
        ValueError: `trim` is not `[in, out]` source seconds inside the shot.
    """
    a, b = shot["candidate"]["source_start"], shot["candidate"]["source_end"]
    if trim is None:
        return a, b
    if (not isinstance(trim, (list, tuple)) or len(trim) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in trim)
            or not a - 0.05 <= trim[0] < trim[1] <= b + 0.05):
        raise ValueError(f"trim {trim} of shot {shot['shot_id'][:8]} must be [in, out] inside its {a:.2f}-{b:.2f} s")
    return max(a, float(trim[0])), min(b, float(trim[1]))


def desired_holds(holds: Sequence[Optional[float]], lengths: Sequence[float], duration: float,
                  min_hold: float) -> List[float]:
    """Return each shot's ideal hold: the agent's wish or an even share of the rest, scaled to `duration`.

    Raises:
        ValueError: A wish under `min_hold` or over its shot's kept length.
    """
    if len(holds) != len(lengths):
        raise ValueError(f"give holds: one number of seconds or null per shot; got {len(holds)} for {len(lengths)} shots")
    for i, (h, length) in enumerate(zip(holds, lengths)):
        if h is not None and (type(h) not in (int, float) or not min_hold <= h <= length):
            raise ValueError(f"hold {h} of shot {i} must be {min_hold:g}-{length:.1f} s (its kept length)")
    free = [h for h in holds if h is None]
    rest = duration - math.fsum(h for h in holds if h is not None)
    share = max(min_hold, rest / len(free)) if free else 0.0
    wished = [share if h is None else float(h) for h in holds]
    scale = duration / math.fsum(wished)
    return [round(w * scale, 3) for w in wished]


def _check_lengths(shots: List[dict], kept: List[Tuple[float, float]], rates: List[float], lengths: List[float],
                   duration: float, min_hold: float) -> None:
    """Refuse shots that are too short or too many, naming footage the trims leave out.

    Timing checks again with safe spans; this rough check gives a clear message first.
    """
    short = [s["shot_id"][:8] for s, length in zip(shots, lengths) if length < min_hold]
    problems = [f"Shots shorter than {min_hold} s: {', '.join(short)}"] if short else []
    if sum(lengths) < duration:
        # "Add shots" alone grew a cut from 5 to 22 tight trims; name the footage the trims leave.
        spare = [(i, (s["candidate"]["source_end"] - s["candidate"]["source_start"] - (b - a)) / rates[i])
                 for i, (s, (a, b)) in enumerate(zip(shots, kept))]
        spare = sorted(((i, left) for i, left in spare if left >= 0.3), key=lambda item: -item[1])[:5]
        hint = ("; your trims leave out " + ", ".join(f"{left:.1f} s of clip {i}" for i, left in spare) +
                ": widen them" if spare else "")
        problems.append(f"Shots cover {sum(lengths):.1f} of {duration:g} s; add shots or shorten{hint}")
    if problems:
        raise ValueError("; ".join(problems))
    floor = len(shots) * min_hold
    if floor > duration + 1e-8:
        raise ValueError(f"{len(shots)} shots need at least {floor:g} s; remove shots")


def _shot_groups(shots: int, duration: float, ideals: Optional[List[float]]) -> Tuple[List[int], List[float]]:
    """Spread the shots evenly across the fewest groups; each group's seconds softly steady the pace.

    Returns:
        How many shots each group takes, and its seconds; together they fill `duration` exactly.
    """
    count = math.ceil(shots / MAX_SHOTS_PER_GROUP)
    sizes = [shots // count + (i < shots % count) for i in range(count)]
    if ideals is None:
        budgets = [duration * size / shots for size in sizes]
    else:
        # Wished holds move time between the groups too; even budgets would pull it back.
        edges = [sum(sizes[:i]) for i in range(count + 1)]
        budgets = [math.fsum(ideals[a:b]) for a, b in zip(edges, edges[1:])]
    budgets[-1] = duration - math.fsum(budgets[:-1])
    return sizes, budgets


def free_assembly(snapshot: dict, shots: List[dict], duration: float, min_hold: float, rates: List[float],
                  trims: Optional[Sequence[Optional[Sequence[float]]]] = None,
                  holds: Optional[List[Optional[float]]] = None) -> dict:
    """Build a timing-ready assembly that keeps the given shots in order.

    Args:
        trims: Per shot `None` or `[in, out]` source seconds to keep; timing never leaves that part.
        holds: Per shot `None` or desired seconds on screen; kept as `holds`, scaled to `duration`.
        rates: Effective playback multipliers in shot order, after dialogue protection.

    Raises:
        ValueError: A trim outside its shot, a hold outside `min_hold` and its kept length, shots too short
            for `min_hold` or that cannot fill `duration` seconds.
    """
    if trims is not None and len(trims) != len(shots):
        raise ValueError(f"give trims: one [in, out] or null per shot; got {len(trims)} for {len(shots)} shots")
    kept, bad = [], []
    for i, shot in enumerate(shots):
        try:
            kept.append(trim_range(shot, trims[i] if trims else None))
        except ValueError as error:
            bad.append(str(error))
    if bad:
        raise ValueError("; ".join(bad))
    applied = [span if trims and trims[i] is not None else None for i, span in enumerate(kept)]
    repeated = repeat_problem(shots, applied)
    if repeated:
        raise ValueError(repeated)
    lengths = [available_playback_duration(a, b, rate) for (a, b), rate in zip(kept, rates)]
    _check_lengths(shots, kept, rates, lengths, duration, min_hold)
    ideals = desired_holds(holds, lengths, duration, min_hold) if holds is not None else None
    sizes, budgets = _shot_groups(len(shots), duration, ideals)
    groups = [group for group, size in enumerate(sizes) for _ in range(size)]
    return dict(
        source_id=snapshot["source_id"], analysis_id=snapshot["analysis_id"], min_hold=min_hold, group_seconds=budgets,
        **({"holds": ideals} if ideals is not None else {}),
        **({"speeds": rates} if any(rate != 1.0 for rate in rates) else {}),
        shots=[dict(shot_id=s["shot_id"], group=group,
                    source_start=s["candidate"]["source_start"], source_end=s["candidate"]["source_end"],
                    **({"trim": list(trim)} if trim is not None else {}))
               for s, group, trim in zip(shots, groups, applied)],
    )


def _music_window(audio, start: float, duration: float, path) -> MusicAnalysis:
    """Pin the full song analysis to the requested interval in song seconds."""
    if path is not None:
        music = load_music(path, audio)
    else:
        from clipflow.source.music.song_analysis import analyze_music_with_activity

        music = analyze_music_with_activity(str(audio), target_window=max(15, duration)).music
    if type(start) not in (int, float) or not math.isfinite(start) or start < 0 or start + duration > music.duration + 1e-6:
        raise ValueError(
            f"Music window {start:g}-{start + duration:g} s must lie within the {music.duration:.2f} s song"
        )
    # Beats and onsets cover the whole song whatever window the analysis preferred.
    return music.model_copy(update=dict(best_start=start, best_end=min(start + duration, music.duration)))


def trim_safe_spans(by_id: dict, shots: list) -> dict:
    """Apply each clip's trim to the safe source spans shared by all uses of its shot."""
    trimmed = {}
    for i, shot in enumerate(shots):
        spans = by_id[shot["shot_id"]]
        if shot.get("trim"):
            a, b = shot["trim"]
            spans = [(max(x, a), min(y, b)) for x, y in spans if max(x, a) < min(y, b)]
        trimmed[str(i)] = spans
    return trimmed


def _indexed_shots(database: Path, report: dict, video) -> tuple[Path, dict[str, CandidateSegment]]:
    """Recheck catalog bounds and inspect each distinct shot in order of first use."""
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog

    with SourceCatalog(database) as catalog:
        snapshot = catalog.get_analysis(report["source_id"], include_motion=False)
        if snapshot is None or snapshot["analysis_id"] != report["analysis_id"]:
            raise ValueError("Sequence does not match the current indexed source")
        source = Path(video).resolve()
        if fingerprint_source(source) != report["source_id"]:
            raise ValueError("Source changed since sequence planning")
        by_id = {s["shot_id"]: s for s in snapshot["shots"]}
        candidates = {}
        for shot in report["shots"]:
            sid = shot["shot_id"]
            if sid not in candidates:
                candidates[sid] = CandidateSegment.model_validate(by_id[sid]["candidate"])
            candidate = candidates[sid]
            if [candidate.source_start, candidate.source_end] != [shot["source_start"], shot["source_end"]]:
                raise ValueError("Sequence ranges differ from the indexed source")
    return source, candidates


def _check_capacity(spans: list, speeds: list, minimum: float, duration: float) -> None:
    """Require room for the shortest hold in every shot and for the whole edit together."""
    capacities = [max((available_playback_duration(a, b, speed) for a, b in options), default=0)
                  for options, speed in zip(spans, speeds)]
    if any(c < minimum for c in capacities) or sum(capacities) + 1e-8 < duration:
        raise ValueError("Selected chapter source capacity cannot fit the target duration")


def free_edit(video: PathLike, shots: List[str], audio: PathLike, output: PathLike, *, music_start: float,
              duration: float, catalog: PathLike, music: Optional[PathLike], trims: Optional[List[Optional[List[float]]]],
              holds: Optional[List[Optional[float]]], speeds: List[float], min_hold: Optional[float],
              cut_times: Optional[List[Optional[float]]]) -> tuple[Path, dict, dict, Optional[List[float]]]:
    """Time one clip per shot and publish its assembly, plan and diagnostics.

    Returns:
        Plan path, plan data, timing diagnostics and scaled holds in shot order.
    """
    from clipflow.editing.review.inspection_cache import cached_safe_spans
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.scenes.scene_inspection import inspect_visual_sources

    with SourceCatalog(Path(catalog)) as database:
        snapshot = database.get_analysis(fingerprint_source(video), include_motion=False)
        if snapshot is None:
            raise ValueError(f"Index {Path(video).name} first")
        picked = resolve_shot_ids(snapshot, shots, allow_repeats=True)
    assembly = Path(output).with_suffix(".assembly.json")
    report = free_assembly(snapshot, picked, duration, cut_min_hold(min_hold), speeds, trims, holds)
    if cut_times is not None:
        report["cut_times"] = cut_times
    write_json_atomic(assembly, report, ensure_ascii=False, overwrite=False)
    raw = assembly.read_bytes()
    music_window = _music_window(audio, music_start, duration, music)
    audio, output = Path(audio).resolve(), Path(output).resolve()
    database_path = Path(catalog).resolve()
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")
    plan_path = output.with_suffix(".edit_plan.json")
    timing_path = output.with_suffix(".timing.json")
    if output.suffix.lower() != ".mp4" or any(
        p.exists() or p.is_symlink() for p in (output, plan_path, timing_path)
    ):
        raise ValueError("Choose a new MP4 destination and unused timing/plan sidecars")
    source, candidates = _indexed_shots(database_path, report, video)
    options = dict(chapter_indices=[shot["group"] for shot in report["shots"]], chapter_durations=report["group_seconds"],
                   min_hold=report["min_hold"], **{key: report[key] for key in ("speeds", "holds") if key in report})
    audio_hash = fingerprint_source(audio)
    measured = cached_safe_spans(list(candidates.values()), report["source_id"], database_path.parent,
                                 scene_workers=None, inspect=inspect_visual_sources)
    by_id = {sid: measured[str(i)] for i, sid in enumerate(candidates)}
    safe = trim_safe_spans(by_id, report["shots"])
    spans = list(safe.values())
    _check_capacity(spans, speeds, report["min_hold"], duration)
    if (
        Path(music_window.file_path).resolve() != audio
        or abs(music_window.best_end - music_window.best_start - duration) > 1e-6
    ):
        raise ValueError("A fixed music window needs the same audio at the edit duration")
    timing = time_ordered_sequence(music_window, spans, duration=duration, cut_times=report.get("cut_times"), **options)
    plan = EditPlan(
        music_path=str(audio),
        music_start=timing["boundaries"][0],
        music_end=timing["boundaries"][-1],
        clips=[TimelineClip(asset_path=str(source), **p) for p in timing["placements"]],
    )
    if (
        fingerprint_source(source) != report["source_id"]
        or assembly.read_bytes() != raw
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
    data = plan.model_dump(mode="json")
    write_json_atomic(plan_path, data, overwrite=False)
    write_json_atomic(timing_path, diagnostics, ensure_ascii=False, overwrite=False)
    return plan_path, data, diagnostics, report.get("holds")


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
