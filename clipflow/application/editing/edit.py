"""Compose persistent catalog planning stages under one resumable dispatch budget."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Set, Union

from clipflow.application.editing.job import CatalogJob, _BudgetExhausted, _digest
from clipflow.application.editing.planning import assemble_outline, outline_source, scope_shot_ids
from clipflow.application.editing.false_descriptions import retire_false_descriptions
from clipflow.application.editing.preflight import (
    SUPPORT_MARGIN,
    _capacity_preflight,
    _check_interpretation,
    supporting_capacity,
    verified_repair_feedback,
)
from clipflow.application.editing.retrieval import (
    reject_talking_candidates,
    retrieve_outline,
    talking_shot_ids,
    trust_outline_citations,
)
from clipflow.application.editing.timing import best_music_window, fixed_music_window, time_sequence
from clipflow.application.editing.validation import validate_sequence_outline
from clipflow.contracts.sequence import MAX_SEQUENCE_CHAPTERS
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock
from clipflow.contracts.plan import EditPlan
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning import CUT_MIN_HOLD_SECONDS, beat_grid, music_cut_points, offbeat_cut_options
from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS
from clipflow.rendering import render_preview


def catalog_edit(
    video_path: Union[Path, str],
    audio_path: Union[Path, str],
    output_path: Union[Path, str],
    *,
    catalog_path: Union[Path, str],
    theme: str,
    provider: Any,
    duration: float = DEFAULT_EDIT_SECONDS,
    chapter_count: int = 4,
    max_model_dispatches: int = 0,
    max_outline_repairs: int = 1,
    interpretation_path: Optional[Union[Path, str]] = None,
    render: bool = False,
    encoder: Optional[Any] = None,
    scene_workers: int = 1,
    prepared_outline_path: Optional[Union[Path, str]] = None,
    shot_scope: Optional[Sequence[str]] = None,
    music_start: Optional[float] = None,
    known_talking: Optional[Callable[[], Set[str]]] = None,
    trust_outline: bool = False,
) -> Dict[str, Any]:
    """Build a catalog edit, reusing completed stages and preserving unsuccessful work.

    :param max_model_dispatches: Total fresh dispatch ceiling across this job's resumes; failed calls count.
    :param interpretation_path: Optional existing audio interpretation; new audio requests are forbidden.
    :param shot_scope: Shot IDs the outline and search may use; ``None`` keeps the whole catalog.
    :param music_start: Song second where the edit begins; ``None`` lets timing pick the window.
    :param known_talking: Returns shots seen elsewhere with a talking face, such as by other song chapters.
    :param trust_outline: Take the outline's card-chosen shots without the image check, and the first
        timed assembly without a model choice.
    :returns: Planned/rendered result or explicit budget, capacity or editorial status.
    :raises ValueError: Changed job identity, changed artifacts or unsafe output destinations.
    """
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration <= 0
        or type(chapter_count) is not int
        or not 1 <= chapter_count <= MAX_SEQUENCE_CHAPTERS
        or type(max_model_dispatches) is not int
        or max_model_dispatches < 0
        or type(max_outline_repairs) is not int
        or not 0 <= max_outline_repairs <= 2
        or not isinstance(theme, str)
        or not theme.strip()
    ):
        raise ValueError(f"Use positive duration, 1–{MAX_SEQUENCE_CHAPTERS} chapters, 0–2 repairs and a nonnegative dispatch budget")
    if Path(output_path).is_symlink():
        raise ValueError("Output must not be a symlink")
    if shot_scope is not None and prepared_outline_path is not None:
        raise ValueError("Use either a prepared outline or a shot scope")
    if music_start is not None and interpretation_path is not None:
        raise ValueError("A fixed music window does not support adaptive pacing yet")
    if prepared_outline_path is not None and Path(prepared_outline_path).is_symlink():
        raise ValueError("Prepared outline must not be a symlink")
    video, audio, output, database = (
        Path(p).resolve() for p in (video_path, audio_path, output_path, catalog_path)
    )
    interpretation = Path(interpretation_path).resolve() if interpretation_path is not None else None
    prepared_outline = Path(prepared_outline_path).resolve() if prepared_outline_path is not None else None
    plan_path, timing_path = output.with_suffix(".edit_plan.json"), output.with_suffix(".timing.json")
    job = output.with_suffix(".catalog-job")
    inputs = (
        [video, audio, database]
        + ([interpretation] if interpretation else [])
        + ([prepared_outline] if prepared_outline else [])
    )
    if (
        output.suffix.lower() != ".mp4"
        or any(not p.is_file() for p in inputs)
        or any(p in inputs or p.is_symlink() for p in (output, plan_path, timing_path, job))
        or any(job in p.parents for p in inputs)
    ):
        raise ValueError("Use existing inputs and a separate MP4 output/job directory")
    # Checked before any request: a window past the song's end fails here, not after planning.
    if music_start is not None:
        music_window = fixed_music_window(audio, music_start, duration)
    elif interpretation is None:
        # Live c245352e: capacity alone passed assembly, then no beat assignment fit the 12 shots.
        music_window = best_music_window(audio, duration)
    else:
        music_window = None
    source_id, audio_id = fingerprint_source(video), fingerprint_source(audio)
    with SourceCatalog(database) as catalog:
        snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            raise ValueError("Run index-source and describe-source before catalog-edit")
        scope = None if shot_scope is None else scope_shot_ids(snapshot, shot_scope)
        observations = []
        for shot in snapshot["shots"]:
            if scope is not None and shot["shot_id"] not in scope:
                continue
            ready = next(
                (r for r in catalog.descriptions_for(shot["shot_id"]) if r["status"] == "ready"), None
            )
            if ready:
                observations.append(ready)
    prepared_report: Optional[Dict[str, Any]] = None
    if prepared_outline is not None:
        raw_prepared = json.loads(prepared_outline.read_text(encoding="utf-8"))
        if (
            not isinstance(raw_prepared, dict)
            or raw_prepared.get("status") != "ready"
            or raw_prepared.get("source_id") != source_id
            or raw_prepared.get("analysis_id") != snapshot["analysis_id"]
            or raw_prepared.get("target_duration") != duration
        ):
            raise ValueError("Prepared outline provenance or target duration mismatch")
        outline_obj, validated_parts = validate_sequence_outline(
            json.dumps(
                {k: raw_prepared[k] for k in ("status", "summary", "chapters")},
                ensure_ascii=False,
            ),
            {shot["shot_id"] for shot in snapshot["shots"]},
            duration,
            chapter_count,
        )
        if raw_prepared.get("parts") != validated_parts:
            raise ValueError("Prepared outline parts do not match canonical sequence outline")
        prepared_report = {
            **raw_prepared,
            "status": outline_obj.status,
            "summary": outline_obj.summary,
            "chapters": [c.model_dump() for c in outline_obj.chapters],
            "parts": validated_parts,
            "target_duration": duration,
        }
    identity = dict(
        version=1,
        source_id=source_id,
        audio_id=audio_id,
        source=str(video),
        audio=str(audio),
        catalog=str(database),
        analysis_id=snapshot["analysis_id"],
        theme=theme.strip(),
        duration=duration,
        chapter_count=chapter_count,
        max_outline_repairs=max_outline_repairs,
        provider=provider.name,
        model=provider.model,
        observations=hashlib.sha256(json.dumps(observations, sort_keys=True).encode()).hexdigest(),
        interpretation_sha256=_digest(interpretation) if interpretation else None,
    )
    if prepared_outline is not None:
        identity["prepared_outline_sha256"] = _digest(prepared_outline)
    if scope is not None:
        # A resumed job must keep its scope; unscoped identities stay unchanged.
        identity["shot_scope_sha256"] = hashlib.sha256(json.dumps(sorted(scope)).encode()).hexdigest()
    if music_start is not None:
        # Unset keeps existing job identities.
        identity["music_start"] = music_start
    if trust_outline:
        identity["trust_outline"] = True
    job.mkdir(parents=True, exist_ok=True)
    state_path = job / "state.json"
    if state_path.is_symlink():
        raise ValueError("Job state must not be a symlink")
    with description_lock(state_path):
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["identity"] != identity:
                raise ValueError("Job identity changed; use the original inputs/settings or a new output")
        else:
            if any(p.exists() for p in (output, plan_path, timing_path)):
                raise ValueError("Refusing to overwrite an existing output without a matching job")
            if interpretation:
                _check_interpretation(interpretation, audio, audio_id, duration)
            state = dict(identity=identity, attempts=[], stages={}, published={})
            write_json_atomic(state_path, state, ensure_ascii=False, overwrite=False)
        run = CatalogJob(job, state_path, state)
        save, result, step = run.save, run.result, run.step

        budgeted = run.budgeted_provider(provider, max_model_dispatches)

        for path, digest in state["published"].items():
            if not Path(path).is_file() or _digest(path) != digest:
                raise ValueError("Published output changed")
        if output.exists() and str(output) not in state["published"]:
            raise ValueError("Refusing to overwrite an unrecorded render")
        feedback = ""
        points = offbeat_points = grid = None
        if music_window is not None:
            start = music_window.best_start
            grid = beat_grid(music_window, start, duration)
            points = music_cut_points(music_window, start, start + duration)
            # Same fallback rule as assembly, so the preflight never stops what assembly could time.
            offbeat_points = music_cut_points(
                music_window,
                start,
                start + duration,
                offbeat_cut_options(music_window, start, start + duration)["preferred_cuts"],
            )
        known: dict = {}
        draft = False
        try:
            for revision in range(max_outline_repairs + 1 if prepared_report is None else 1):
                if prepared_report is not None:
                    outline, outlined = step(
                        "outline-0",
                        lambda p: write_json_atomic(p, prepared_report, ensure_ascii=False, overwrite=False),
                        dict(source_id=source_id, analysis_id=snapshot["analysis_id"]),
                    )
                else:
                    outline, outlined = step(
                        f"outline-{revision}",
                        lambda p, feedback=feedback: outline_source(
                            video,
                            database,
                            theme=theme.strip() + feedback,
                            output_path=p,
                            duration=duration,
                            chapter_count=chapter_count,
                            provider=budgeted,
                            shot_scope=shot_scope,
                            beat_grid=grid,
                        ),
                        dict(source_id=source_id, analysis_id=snapshot["analysis_id"]),
                    )
                    if outlined["status"] != "ready":
                        return result("insufficient_context", stage="outline", outline=str(outline))
                last = prepared_report is not None or revision == max_outline_repairs
                support = supporting_capacity(outline, snapshot)
                if not last and support + 1e-8 < duration * SUPPORT_MARGIN:
                    # Free check: the outline's own shots cannot fill the edit, so revise it before any search.
                    feedback = (
                        f"\nLocal plan feedback: one distinct supporting shot per need gives at most {support:.2f}"
                        f" of {duration:.2f} s. Each need becomes one shot no longer than its available_duration."
                        f" Add needs or choose longer supporting shots so they total at least"
                        f" {duration * SUPPORT_MARGIN:.1f} s; never repeat or stretch footage."
                    )
                    continue
                retrieved, _ = step(
                    f"preflight-retrieval-{revision}",
                    lambda p, outline=outline: retrieve_outline(
                        outline, database, output_path=p, encoder=encoder,
                        # Fast edits widen short needs with the cited shots' source neighbours first.
                        neighbours=trust_outline,
                    ),
                    dict(outline_sha256=_digest(outline)),
                )
                _, preflight = step(
                    f"capacity-{revision}",
                    lambda p, retrieved=retrieved: _capacity_preflight(
                        retrieved, database, p, scene_workers=scene_workers, points=points, offbeat_points=offbeat_points
                    ),
                    dict(retrieval_sha256=_digest(retrieved)),
                )
                hits = 6
                if preflight["status"] == "insufficient_capacity":
                    # Retrieval is local and free: try more hits per need before paying for a new outline.
                    wide, _ = step(
                        f"preflight-retrieval-wide-{revision}",
                        lambda p, outline=outline: retrieve_outline(
                            outline, database, output_path=p, encoder=encoder, hits_per_need=10,
                            neighbours=trust_outline,
                        ),
                        dict(outline_sha256=_digest(outline)),
                    )
                    _, wide_check = step(
                        f"capacity-wide-{revision}",
                        lambda p, wide=wide: _capacity_preflight(
                            wide, database, p, scene_workers=scene_workers, points=points, offbeat_points=offbeat_points
                        ),
                        dict(retrieval_sha256=_digest(wide)),
                    )
                    if wide_check["status"] == "feasible" or wide_check.get("offbeat_feasible"):
                        retrieved, preflight, hits = wide, wide_check, 10
                if preflight["status"] != "feasible":
                    # An exhausted search found no assignment either; a revised outline can still help.
                    if not last:
                        feedback = (
                            "\nLocal capacity feedback: the previous outline cannot cover "
                            + str(duration)
                            + " seconds with distinct retrieved shots at the minimum hold. Each need becomes exactly "
                            "one shot. Revise the full outline with enough distinct supported needs and a supported "
                            "ending; never repeat or stretch footage. Inspected source capacities in seconds: "
                            + json.dumps(preflight["capacities"], sort_keys=True)
                        )
                        if points is not None and len(points) > 1 and points[1] - points[0] > 1:
                            # Live chapter 0: a 2.3 s eventless intro rejected every short opening shot.
                            feedback += (
                                f" The music has no beat or onset for the first {points[1] - points[0]:.2f} s,"
                                " so the first shot needs at least that long."
                            )
                        best = preflight.get("max_distinct_capacity")
                        if best is not None and best + 1e-8 < duration:
                            needs = len(json.loads(Path(retrieved).read_text(encoding="utf-8"))["parts"])
                            feedback += (
                                f" Exact check: distinct retrieved shots fill at most {best:.2f} of {duration:.2f} s"
                                f" ({best / needs:.2f} s per need); plan at least"
                                f" {math.ceil(duration * needs / best)} needs."
                            )
                        continue
                    if preflight["status"] == "insufficient_capacity":
                        # Even unchecked footage is short: paid image checks cannot produce a full draft.
                        return result(
                            preflight["status"],
                            stage="preflight",
                            outline=str(outline),
                            max_distinct_capacity=preflight.get("max_distinct_capacity"),
                        )
                    # Only timing is in doubt: verification follows, and a failed check becomes a draft.
                if trust_outline:
                    # Fast edits: the outline chose each shot from its image card; skip the paid check.
                    verified, checks = step(
                        f"trusted-{revision}",
                        lambda p, retrieved=retrieved: write_json_atomic(
                            p, trust_outline_citations(retrieved), ensure_ascii=False, overwrite=False
                        ),
                        dict(retrieval_sha256=_digest(retrieved)),
                    )
                else:
                    verified, checks = step(
                        # A wide list gets its own stage, so default-width jobs resume unchanged.
                        f"verified-{revision}" if hits == 6 else f"verified-wide-{revision}",
                        lambda p, outline=outline, known=dict(known): retrieve_outline(
                            outline,
                            database,
                            output_path=p,
                            provider=budgeted,
                            encoder=encoder,
                            max_model_dispatches=8,
                            known_decisions=known,
                            hits_per_need=hits,
                            # A wide list needs smaller batches so the 20-image cap still checks its candidates.
                            # 12 needs fill one sheet with every first hit and most second hits; b1b51267 used a
                            # first hit for 140 of 144 needs, and the top-up still checks needs left without one.
                            batch_size=12 if hits == 6 else 4,
                        ),
                        dict(outline_sha256=_digest(outline)),
                    )
                # Remember checked pairs so a repair revision pays only for new ones.
                for part in json.loads(Path(verified).read_text(encoding="utf-8"))["parts"]:
                    for candidate in part["candidates"]:
                        if candidate["verdict"] != "not_checked":
                            known[(part["visual_query"], candidate["shot_id"])] = dict(
                                verdict=candidate["verdict"], reason=candidate["reason"],
                                # A reused verdict keeps its talking face, or the repair would show it.
                                **({"talking_mouth": candidate["talking_mouth"]}
                                   if "talking_mouth" in candidate else {}),
                            )
                # Live b047597c: no voice plays here, so a talking face moves without its sound. Such
                # shots count as rejected: a repair asks for a quiet moment, and a draft may still use them.
                talking = talking_shot_ids(verified) | (known_talking() if known_talking else set())
                verified, _ = step(
                    f"quiet-{revision}",
                    lambda p, verified=verified, talking=talking: write_json_atomic(
                        p, reject_talking_candidates(verified, talking), ensure_ascii=False, overwrite=False
                    ),
                    dict(retrieval_sha256=_digest(verified)),
                )
                # A need without confirmed shots is a shortfall too: repair it, or let the draft widen it.
                _, confirmed = step(
                    f"verified-capacity-{revision}",
                    lambda p, verified=verified: _capacity_preflight(
                        verified,
                        database,
                        p,
                        scene_workers=scene_workers,
                        points=points,
                        offbeat_points=offbeat_points,
                        confirmed_only=True,
                    ),
                    dict(retrieval_sha256=_digest(verified)),
                )
                if checks["distinct_assignment_possible"] and (
                    confirmed["status"] == "feasible" or confirmed.get("offbeat_feasible")
                ):
                    break
                if last:
                    draft = True  # Never cut the song: a flagged full-length draft goes to a human.
                    break
                # Repair: the next outline sees what verification left and what it rejected.
                feedback = verified_repair_feedback(verified, confirmed, points=points)
            # A draft lets assembly widen the weakest needs, one at a time, past confirmed shots.
            verdicts = ("confirmed",) if not draft else ("confirmed", "uncertain", "not_checked", "rejected")
            assembly, assembled = step(
                "assembly" if not draft else "draft-assembly",
                lambda p: assemble_outline(
                    verified,
                    database,
                    output_path=p,
                    provider=budgeted,
                    max_model_dispatches=0 if trust_outline else 1,
                    scene_workers=scene_workers,
                    music_window=music_window,
                    verdicts=verdicts,
                    min_hold=CUT_MIN_HOLD_SECONDS,
                    auto_select=trust_outline,
                ),
                dict(retrieval_sha256=_digest(verified)),
            )
            if assembled["status"] != "assembled_untimed":
                return result(
                    "verified_capacity_short" if draft else assembled["status"],
                    stage="assembly",
                    assembly=str(assembly),
                    **(dict(candidates=str(verified)) if draft else {}),
                )

            def timing_operation(path):
                index = 0
                while any(
                    (job / f"timed-{index}").with_suffix(s).exists()
                    for s in (".mp4", ".edit_plan.json", ".timing.json")
                ):
                    index += 1
                timed = time_sequence(
                    assembly,
                    audio,
                    job / f"timed-{index}.mp4",
                    catalog_path=database,
                    duration=duration,
                    pacing_provider=budgeted if interpretation else None,
                    interpretation_path=interpretation,
                    music_window=music_window,
                )
                artifacts = {Path(timed[k]).name: _digest(timed[k]) for k in ("plan", "timing")}
                write_json_atomic(
                    path, dict(timed, artifacts=artifacts, assembly_sha256=_digest(assembly)), overwrite=False
                )

            _, timed = step("timing", timing_operation, dict(assembly_sha256=_digest(assembly)))
        except _BudgetExhausted:
            return result("budget_exhausted", message="Increase max_model_requests when restarting the edit")
        finally:
            # Live e9bf737e: false descriptions failed every run; the next run describes those shots again.
            retire_false_descriptions(job, database, encoder)
        if fingerprint_source(video) != source_id or fingerprint_source(audio) != audio_id:
            raise ValueError("Source or audio changed during catalog planning")
        for source, destination in ((Path(timed["plan"]), plan_path), (Path(timed["timing"]), timing_path)):
            data = json.loads(source.read_text(encoding="utf-8"))
            if destination.exists():
                if json.loads(destination.read_text(encoding="utf-8")) != data:
                    raise ValueError("Refusing to overwrite a changed plan/timing output")
            else:
                write_json_atomic(destination, data, ensure_ascii=False, overwrite=False)
            state["published"][str(destination)] = _digest(destination)
            save()
        plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        if render and not output.exists():
            render_preview(plan, str(output))
            state["published"][str(output)] = _digest(output)
            save()
        review = json.loads(Path(assembly).read_text(encoding="utf-8")).get("review", [])
        return result(
            "draft_needs_review" if draft else ("rendered" if output.exists() else "planned"),
            **(dict(review=review) if draft else {}),
            output=str(output),
            plan=str(plan_path),
            timing=str(timing_path),
            clips=len(plan.clips),
            duration=duration,
        )


__all__ = ["catalog_edit"]
