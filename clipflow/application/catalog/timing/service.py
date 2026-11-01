"""Inspect a grounded sequence, time it locally and optionally render its preview."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from clipflow.application.catalog.validation import timed_assembly_options
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.music import MusicAnalysis
from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.music import analyze_music_with_activity
from clipflow.planning import time_ordered_sequence
from clipflow.rendering import render_preview
from clipflow.scenes import inspect_visual_sources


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
):
    """Publish safe timing diagnostics, optionally using explicitly enabled adaptive pacing."""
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
        snapshot = catalog.get_analysis(report["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != report["analysis_id"]:
            raise ValueError("Sequence does not match the current indexed source")
        source = Path(snapshot["source_path"])
        if fingerprint_source(source) != report["source_id"]:
            raise ValueError("Source changed since sequence planning")
        by_id = {s["shot_id"]: s for s in snapshot["shots"]}
        if assembled:
            chapter_options = timed_assembly_options(report, set(by_id), duration)
        ids = [s["shot_id"] for s in report["shots"]]
        if len(ids) != len(set(ids)):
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
    safe = inspect_visual_sources(list(range(len(candidates))), candidates, scene_workers=1)
    if assembled:
        minimum = chapter_options["min_hold"]
        capacities = [
            max((b - a - 1 / 30 for a, b in safe[str(i)]), default=0) for i in range(len(candidates))
        ]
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
        from clipflow.application.catalog.timing.pacing import cached_sequence_pacing

        max_hold = max((b - a - 1 / 30 for choices in safe.values() for a, b in choices), default=0)
        brief = (
            report["theme"]
            + "\nOrdered visual needs and safe capacities:\n"
            + json.dumps(
                [
                    dict(
                        purpose=p["purpose"],
                        max_hold=max((b - a - 1 / 30 for a, b in safe[str(i)]), default=0),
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
    timing = time_ordered_sequence(
        music,
        [safe[str(i)] for i in range(len(candidates))],
        duration=duration,
        pacing_spans=pacing_spans,
        fixed_start=fixed_start,
        **chapter_options,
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
