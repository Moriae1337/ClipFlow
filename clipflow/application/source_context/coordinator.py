"""End-to-end hierarchical context coordinator with immutable revisions and unified ledger."""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
from uuid import uuid4

from clipflow.application.source_context.models import (
    BlockManifest,
    BlockRecipe,
    BlockShotObservation,
    MacroOutlineResult,
    ManifestShot,
    SelectionScope,
    SourceOverview,
)
from clipflow.application.source_context.overview import (
    DEFAULT_BLOCK_RECIPE,
    _resolve_overview_inputs,
    build_block_manifest,
    build_compact_overview_map,
    prepare_source_overview,
)
from clipflow.application.source_context.planning import plan_hierarchical_outline
from clipflow.application.source_context.preparation import (
    DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE,
    DEFAULT_PREPARATION_BATCH_SHOTS,
    filter_short_shots,
    prepare_scoped_description_wave,
)
from clipflow.application.source_context.run import (
    ContextBudgetExceededError,
    ModelBudgetExhaustedError,
    OverviewValidationError,
    RunRequestLedger,
)
from clipflow.application.source_context.selection import (
    expand_selection_scope,
    resolve_scope_records,
    retrieve_scoped_dialogue,
    select_brief_blocks,
)
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS, DEFAULT_MIN_HOLD_SECONDS, DEFAULT_TARGET_THEME

HIERARCHICAL_CONTEXT_POLICY = "hierarchical-context-v1"
MAX_PLANNING_REVISIONS = 2

_TERMINAL_DOWNSTREAM_REASONS = frozenset(
    {
        "model_budget_exhausted",
        "search_budget_exhausted",
        "context_budget_exceeded",
        "invalid_model_output",
    }
)


def _child_attempt_count(state_path: Path) -> int:
    if not state_path.exists():
        return 0
    return len(json.loads(state_path.read_text(encoding="utf-8")).get("attempts", ()))


def _file_sha256(path: Union[Path, str]) -> str:
    from clipflow.application.editing.job import _digest

    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"Expected existing non-symlink file: {target}")
    return _digest(target)


def _save_state(path: Path, payload: Dict[str, Any]) -> None:
    write_json_atomic(path, payload, ensure_ascii=False, overwrite=True)


def _failure_result(
    reason: str,
    stage: str,
    *,
    job: Path,
    ledger: RunRequestLedger,
    before_dispatches: int,
    before_hits: int,
    revision_id: Optional[str] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "status": reason,
        "context_policy": HIERARCHICAL_CONTEXT_POLICY,
        "stage": stage,
        "revision_id": revision_id,
        "job": str(job),
        "model_dispatches": ledger.total_dispatches,
        "new_model_dispatches": ledger.total_dispatches - before_dispatches,
        "cache_hits": ledger.total_cache_hits - before_hits,
        **({"error": error} if error else {}),
    }


def _scope_to_dict(scope: SelectionScope) -> Dict[str, Any]:
    return {
        "selection_id": scope.selection_id,
        "brief": scope.brief,
        "overview_digest": scope.overview_digest,
        "initial_block_ids": list(scope.initial_block_ids),
        "expanded_block_ids": list(scope.expanded_block_ids),
        "expansion_reason": scope.expansion_reason,
        "rationale": scope.rationale,
        "local_search_queries": list(scope.local_search_queries),
    }


def _scope_from_dict(data: Mapping[str, Any]) -> SelectionScope:
    return SelectionScope(
        selection_id=str(data["selection_id"]),
        brief=str(data["brief"]),
        overview_digest=str(data["overview_digest"]),
        initial_block_ids=tuple(data["initial_block_ids"]),
        expanded_block_ids=tuple(data.get("expanded_block_ids", ())),
        expansion_reason=data.get("expansion_reason"),
        rationale=str(data["rationale"]),
        local_search_queries=tuple(data.get("local_search_queries", ())),
    )


def _scoped_overview_view(overview: SourceOverview, scope: SelectionScope) -> SourceOverview:
    active_set = set(scope.active_block_ids)
    filtered_blocks = tuple(item for item in overview.blocks if item.block.block_id in active_set)
    body = {
        "parent_overview_digest": overview.overview_digest,
        "selection_id": scope.selection_id,
        "active_block_ids": list(scope.active_block_ids),
    }
    return SourceOverview(
        overview_digest=digest_json(body, ensure_ascii=False),
        recipe_version=overview.recipe_version,
        manifest=overview.manifest,
        blocks=filtered_blocks,
    )


def _collect_catalog_evidence_stamp(
    *,
    catalog: Any,
    snapshot: Mapping[str, Any],
    catalog_dir: Path,
) -> Tuple[Optional[str], int, Set[str]]:
    """Verify ready descriptions match files on disk and return an order-independent stamp."""
    from clipflow.application.sources.descriptions import has_ready_description

    ready = 0
    declared_ready = 0
    ready_shot_ids: Set[str] = set()
    ready_records: List[Tuple[str, Tuple[str, str, str]]] = []
    for shot in snapshot["shots"]:
        sid = shot["shot_id"]
        rows = catalog.descriptions_for(sid)
        ready_row = next((r for r in rows if r["status"] == "ready"), None)
        if ready_row is not None:
            declared_ready += 1
        if has_ready_description(catalog, shot, catalog_dir):
            ready += 1
            ready_shot_ids.add(sid)
            if ready_row is not None:
                key = (str(ready_row["key"][0]), str(ready_row["key"][1]), str(ready_row["key"][2]))
                ready_records.append((sid, key))
    if ready != declared_ready:
        return None, ready, ready_shot_ids
    ready_records.sort(key=lambda item: item[0])
    stamp = digest_json(
        {"analysis_id": snapshot["analysis_id"], "ready": [[sid, list(k)] for sid, k in ready_records]},
        ensure_ascii=False,
    )
    return stamp, ready, ready_shot_ids


def _resolve_frozen_manifest_and_observations(
    *,
    catalog: Any,
    source_id: str,
    analysis_version: str,
    transcript_id: Optional[str],
    recipe: BlockRecipe,
) -> Tuple[Dict[str, Any], BlockManifest, List[ManifestShot], Dict[str, BlockShotObservation]]:
    (
        snapshot,
        resolved_duration,
        manifest_shots,
        ready_keys,
        observations_by_shot,
        manifest_segments,
        _,
    ) = _resolve_overview_inputs(
        catalog=catalog,
        source_id=source_id,
        analysis_version=analysis_version,
        source_duration=None,
        transcript_id=transcript_id,
    )
    manifest = build_block_manifest(
        source_id=source_id,
        analysis_id=snapshot["analysis_id"],
        source_duration=resolved_duration,
        shots=manifest_shots,
        ready_description_keys=ready_keys,
        transcript_id=transcript_id,
        segments=manifest_segments,
        recipe=recipe,
    )
    return snapshot, manifest, manifest_shots, observations_by_shot


def _scoped_capacity_needs_wave(
    manifest: BlockManifest,
    manifest_shots: Sequence[ManifestShot],
    ready_shot_ids: Set[str],
    active_block_ids: Sequence[str],
    *,
    duration: float,
    chapters: int,
    min_hold: float,
) -> bool:
    """Return True when active blocks have sparse ready footage and undescribed eligible shots remain."""
    if not active_block_ids:
        return False
    scoped_ids, _ = resolve_scope_records(manifest, active_block_ids, include_overlapping=True)
    scoped_set = set(scoped_ids)
    eligible, _ = filter_short_shots(
        [shot for shot in manifest_shots if shot.shot_id in scoped_set], min_hold=min_hold
    )
    if not eligible:
        return False
    ready_eligible = [shot for shot in eligible if shot.shot_id in ready_shot_ids]
    if len(ready_eligible) == len(eligible):
        return False
    if len(ready_eligible) < min(chapters, len(eligible)):
        return True
    ready_duration = sum(shot.source_end - shot.source_start for shot in ready_eligible)
    total_eligible_duration = sum(shot.source_end - shot.source_start for shot in eligible)
    return ready_duration < min(float(duration) * 1.1, total_eligible_duration)


def _has_undescribed_eligible_shots(
    manifest: BlockManifest,
    manifest_shots: Sequence[ManifestShot],
    ready_shot_ids: Set[str],
    block_ids: Sequence[str],
    *,
    min_hold: float,
) -> bool:
    if not block_ids:
        return False
    scoped_ids, _ = resolve_scope_records(manifest, block_ids, include_overlapping=True)
    scoped_set = set(scoped_ids)
    eligible, _ = filter_short_shots(
        [shot for shot in manifest_shots if shot.shot_id in scoped_set], min_hold=min_hold
    )
    return any(shot.shot_id not in ready_shot_ids for shot in eligible)


def _publish_artifacts(
    *,
    json_outputs: Mapping[Path, Dict[str, Any]],
    preview_source: Optional[Path],
    preview_dest: Optional[Path],
    state: Dict[str, Any],
    state_path: Path,
    check_cancelled: Callable[[], None],
) -> None:
    """Atomically publish output JSON files and optional preview video without overwriting drifted files."""
    for destination, payload in json_outputs.items():
        if destination.is_symlink():
            raise ValueError(f"Output destination must not be a symlink: {destination}")
        if destination.exists():
            if json.loads(destination.read_text(encoding="utf-8")) != payload:
                raise ValueError(f"Refusing to overwrite changed output: {destination}")
        else:
            write_json_atomic(destination, payload, ensure_ascii=False, overwrite=False)
        state["published"][str(destination)] = _file_sha256(destination)
        _save_state(state_path, state)
        check_cancelled()

    if preview_source is not None and preview_dest is not None:
        if preview_dest.is_symlink():
            raise ValueError("Preview output path must not be a symlink")
        if preview_dest.exists():
            if _file_sha256(preview_dest) != _file_sha256(preview_source):
                raise ValueError("Refusing to overwrite changed rendered preview")
        else:
            staging = preview_dest.with_name(preview_dest.name + "." + uuid4().hex + ".pending")
            try:
                shutil.copyfile(preview_source, staging)
                check_cancelled()
                os.link(staging, preview_dest)
            finally:
                staging.unlink(missing_ok=True)
        state["published"][str(preview_dest)] = _file_sha256(preview_dest)
        _save_state(state_path, state)


def _verify_published_outputs(state: Mapping[str, Any]) -> bool:
    published = state.get("published")
    if not isinstance(published, Mapping) or not published:
        return False
    for path_str, expected_digest in published.items():
        target = Path(path_str)
        if target.is_symlink() or not target.is_file() or _file_sha256(target) != expected_digest:
            return False
    return True


def _extract_voice_script_for_proposal(
    story_report: Mapping[str, Any],
    proposal_index: int,
) -> List[Dict[str, Any]]:
    by_id = {m["option"]["cue_id"]: m for m in story_report["moments"]}
    selected_entry = next(
        (item for item in story_report["stories"] if item.get("proposal_index") == proposal_index),
        story_report["stories"][proposal_index],
    )
    return [
        {
            "cue_id": beat["cue_id"],
            "text": by_id[beat["cue_id"]]["option"]["text"],
            "source_id": by_id[beat["cue_id"]]["option"]["source_id"],
            "source_start": by_id[beat["cue_id"]]["option"]["source_start"],
            "source_end": by_id[beat["cue_id"]]["option"]["source_end"],
            "duration": (
                by_id[beat["cue_id"]]["option"]["source_end"]
                - by_id[beat["cue_id"]]["option"]["source_start"]
            ),
            "meaning": beat["meaning"],
            "context_cue_ids": list(beat.get("context_cue_ids", ())),
            "context_explanation": beat.get("context_explanation", ""),
        }
        for beat in selected_entry["proposal"]["beats"]
    ]


def _classify_macro_failure(macro_res: MacroOutlineResult) -> Tuple[str, str]:
    if macro_res.status in ("model_budget_exhausted", "context_budget_exceeded", "invalid_model_output"):
        return macro_res.status, "macro_outline"
    return "insufficient_context", "macro_outline"


def _classify_editing_failure(result: Mapping[str, Any]) -> Tuple[str, str, bool]:
    """Return ``(normalized_reason, stage, confirmed_capacity_rejected)``."""
    raw_status = str(result.get("status", "insufficient_context"))
    stage = str(result.get("stage", "planning"))
    if raw_status in ("budget_exhausted", "model_budget_exhausted"):
        return "model_budget_exhausted", stage, False
    if raw_status in ("search_budget_exhausted", "context_budget_exceeded", "invalid_model_output"):
        return raw_status, stage, False
    confirmed_rejected = (
        stage
        in (
            "verification",
            "assembly",
            "trim",
            "trim_audit",
            "joint_timing",
            "planning",
        )
        or "capacity" in raw_status
    )
    return raw_status, stage, confirmed_rejected


def _diagnose_insufficient_reason(
    *,
    manifest: BlockManifest,
    manifest_shots: Sequence[ManifestShot],
    ready_shot_ids: Set[str],
    active_block_ids: Sequence[str],
    saw_confirmed_rejection: bool,
    saw_relevant_scope: bool,
    saw_incomplete_overview: bool,
    min_hold: float,
) -> str:
    if saw_confirmed_rejection:
        return "insufficient_confirmed_capacity"
    if saw_incomplete_overview and not saw_relevant_scope:
        return "overview_incomplete"
    all_ids = [block.block_id for block in manifest.blocks]
    if not saw_relevant_scope:
        if not ready_shot_ids and _has_undescribed_eligible_shots(
            manifest, manifest_shots, ready_shot_ids, all_ids, min_hold=min_hold
        ):
            return "insufficient_described_capacity"
        return "no_relevant_evidence"
    if _has_undescribed_eligible_shots(
        manifest, manifest_shots, ready_shot_ids, active_block_ids, min_hold=min_hold
    ):
        return "insufficient_described_capacity"
    if _has_undescribed_eligible_shots(manifest, manifest_shots, ready_shot_ids, all_ids, min_hold=min_hold):
        return "insufficient_described_capacity"
    return "no_relevant_evidence"


def _validate_hierarchical_inputs(
    video_path: Union[Path, str],
    audio_path: Union[Path, str],
    output_path: Union[Path, str],
    catalog_path: Union[Path, str],
    *,
    theme: str,
    duration: float,
    max_model_dispatches: int,
    interpretation_path: Optional[Union[Path, str]],
    encoder: Optional[Any],
    dialogue: bool,
    transcript_path: Optional[Union[Path, str]],
    dialogue_retrieval: bool,
    voice_budget_seconds: Optional[float],
    dialogue_keywords: Optional[Any],
    description_workers: int,
    min_hold: float,
    check_cancelled: Callable[[], None],
) -> Tuple[Path, Path, Path, Path, Optional[Path], Any, float]:
    from clipflow.application.editing.preflight import _check_interpretation
    from clipflow.catalog import fingerprint_source
    from clipflow.catalog.encoder import LocalTextEncoder

    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration <= 0
        or type(max_model_dispatches) is not int
        or max_model_dispatches < 0
        or not isinstance(theme, str)
        or not theme.strip()
        or type(min_hold) not in (int, float)
        or not math.isfinite(min_hold)
        or min_hold < 0
    ):
        raise ValueError("Use positive duration, a nonempty brief and valid numeric limits")
    if type(dialogue) is not bool or (transcript_path is not None and not dialogue):
        raise ValueError("A transcript requires explicit dialogue=True")
    if type(dialogue_retrieval) is not bool:
        raise ValueError("dialogue_retrieval must be a boolean")
    if dialogue and not dialogue_retrieval:
        raise ValueError("hierarchical-context-v1 requires dialogue_retrieval=True when dialogue=True")
    if dialogue_keywords is not None:
        raise ValueError("hierarchical-context-v1 does not support explicit dialogue_keywords")
    if voice_budget_seconds is not None and not dialogue_retrieval:
        raise ValueError("Voice budget requires dialogue_retrieval=True")
    if voice_budget_seconds is not None and (
        type(voice_budget_seconds) not in (int, float)
        or not math.isfinite(voice_budget_seconds)
        or not 0 < voice_budget_seconds <= duration
    ):
        raise ValueError("Voice budget must be positive and not exceed clip duration")
    if type(description_workers) is not int or not 1 <= description_workers <= 8:
        raise ValueError("Description workers must be an integer from 1 to 8")

    budget = float(voice_budget_seconds if voice_budget_seconds is not None else min(duration, 8.0))
    if dialogue_retrieval:
        from clipflow.dialogue.retrieval.requests import validate_retrieval_constraints

        validate_retrieval_constraints(theme, duration, budget)

    check_cancelled()
    requested = [Path(p) for p in (video_path, audio_path, output_path, catalog_path)]
    if any(p.is_symlink() for p in requested):
        raise ValueError("Generation paths must not be symlinks")
    video, audio, output, database = [p.resolve() for p in requested]
    interpretation = Path(interpretation_path).resolve() if interpretation_path else None
    job = output.with_suffix(".catalog-job")
    inputs = [video, audio, database] + ([interpretation] if interpretation else [])
    destinations = [output, output.with_suffix(".edit_plan.json"), output.with_suffix(".timing.json"), job]
    if dialogue:
        destinations.append(output.with_suffix(".dialogue.json"))
    if transcript_path is not None:
        _file_sha256(transcript_path)
        inputs.append(Path(transcript_path).resolve())
    if (
        not video.is_file()
        or not audio.is_file()
        or output.suffix.lower() != ".mp4"
        or database.suffix.lower() not in (".sqlite", ".sqlite3", ".db")
        or database in (video, audio)
        or database.is_dir()
        or any(p in inputs or p.is_symlink() for p in destinations)
        or any(job in p.parents for p in inputs)
    ):
        raise ValueError("Use existing source media, a SQLite catalog and a separate MP4 output")
    if video.with_suffix(".edit_plan.json").is_file():
        raise ValueError("Refusing a generated preview as source; select original footage")
    hstate_path = job / "hierarchical_state.json"
    if not hstate_path.exists() and any(p.exists() for p in destinations if p != job):
        raise ValueError("Refusing to overwrite existing output without a matching catalog job")
    if encoder is None:
        try:
            encoder = LocalTextEncoder()
            encoder.encode(["catalog readiness check"])
        except (ImportError, OSError, ValueError) as error:
            raise ValueError(
                "Catalog search needs a local semantic runtime and cached MiniLM weights; "
                "see README.md#local-search-setup. No model request was made."
            ) from error
    if interpretation:
        _check_interpretation(interpretation, audio, fingerprint_source(audio), duration)
    return video, audio, output, database, interpretation, encoder, budget


def _build_overview_and_select(
    *,
    database: Path,
    source_id: str,
    analysis_version: str,
    theme: str,
    provider: Any,
    cache_root: Path,
    ledger: RunRequestLedger,
    transcript_id: Optional[str],
    recipe: BlockRecipe,
    rev_id: str,
    job: Path,
    before_dispatches: int,
    before_hits: int,
    check_cancelled: Callable[[], None],
) -> Tuple[Optional[SourceOverview], Optional[SelectionScope], Optional[Dict[str, Any]]]:
    from clipflow.catalog import SourceCatalog

    with SourceCatalog(database) as catalog:
        ov_res = prepare_source_overview(
            catalog=catalog,
            source_id=source_id,
            analysis_version=analysis_version,
            provider=provider,
            cache_root=cache_root,
            ledger=ledger,
            transcript_id=transcript_id,
            recipe=recipe,
            revision_id=rev_id,
            check_cancelled=check_cancelled,
        )
    if ov_res.status != "ready" or ov_res.overview is None:
        reason = "overview_incomplete" if ov_res.status == "invalid_model_output" else ov_res.status
        return (
            None,
            None,
            _failure_result(
                reason,
                "overview",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=ov_res.error,
            ),
        )
    try:
        scope, _ = select_brief_blocks(
            overview=ov_res.overview,
            brief=theme,
            provider=provider,
            cache_root=cache_root,
            ledger=ledger,
            revision_id=rev_id,
            check_cancelled=check_cancelled,
        )
    except (ModelBudgetExhaustedError, ContextBudgetExceededError, OverviewValidationError) as error:
        err_reason: str = (
            "model_budget_exhausted"
            if isinstance(error, ModelBudgetExhaustedError)
            else "context_budget_exceeded"
            if isinstance(error, ContextBudgetExceededError)
            else "invalid_model_output"
        )
        return (
            ov_res.overview,
            None,
            _failure_result(
                err_reason,
                "selection",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=str(error),
            ),
        )
    return ov_res.overview, scope, None


def _run_visual_attempt(
    *,
    video: Path,
    audio: Path,
    output: Path,
    database: Path,
    job: Path,
    state: Dict[str, Any],
    state_path: Path,
    rev_state: Dict[str, Any],
    rev_state_path: Path,
    rev_id: str,
    rev_index: int,
    attempt_dir: Path,
    scoped_overview: SourceOverview,
    observations_by_shot: Mapping[str, BlockShotObservation],
    active_scope: SelectionScope,
    snapshot: Mapping[str, Any],
    frozen_stamp: str,
    theme: str,
    duration: float,
    chapters: int,
    render: bool,
    interpretation: Optional[Path],
    encoder: Any,
    provider: Any,
    cache_root: Path,
    ledger: RunRequestLedger,
    scene_workers: int,
    before_dispatches: int,
    before_hits: int,
    check_cancelled: Callable[[], None],
) -> Tuple[str, Optional[Dict[str, Any]], bool]:
    """Execute one visual-only planning/verification attempt inside a frozen revision."""
    from clipflow.application.editing.edit import catalog_edit
    from clipflow.catalog import SourceCatalog

    prepared_outline_path = attempt_dir / "prepared_outline.json"
    macro_res = plan_hierarchical_outline(
        overview=scoped_overview,
        observations_by_shot=observations_by_shot,
        brief=theme,
        duration=duration,
        chapter_count=chapters,
        provider=provider,
        cache_root=cache_root,
        ledger=ledger,
        output_path=None if prepared_outline_path.exists() else prepared_outline_path,
        revision_id=rev_id,
        check_cancelled=check_cancelled,
    )
    if macro_res.status != "ready":
        m_reason, m_stage = _classify_macro_failure(macro_res)
        if m_reason in _TERMINAL_DOWNSTREAM_REASONS:
            return (
                "terminal",
                _failure_result(
                    m_reason,
                    m_stage,
                    job=job,
                    ledger=ledger,
                    before_dispatches=before_dispatches,
                    before_hits=before_hits,
                    revision_id=rev_id,
                    error=macro_res.error,
                ),
                False,
            )
        return "expandable", None, False

    edit_output = attempt_dir / "edit.mp4"
    edit_state_path = edit_output.with_suffix(".catalog-job") / "state.json"
    edit_provider = ledger.provider_for(
        provider, stage="editing_pipeline", revision_id=rev_id, check_cancelled=check_cancelled
    )
    allowed_dispatches = max(0, ledger.remaining_requests() + _child_attempt_count(edit_state_path))
    try:
        edit_res = catalog_edit(
            video,
            audio,
            edit_output,
            catalog_path=database,
            theme=theme,
            provider=edit_provider,
            duration=duration,
            max_model_dispatches=allowed_dispatches,
            interpretation_path=interpretation,
            render=render,
            encoder=encoder,
            chapter_count=chapters,
            scene_workers=scene_workers,
            prepared_outline_path=prepared_outline_path,
        )
    except ModelBudgetExhaustedError as error:
        return (
            "terminal",
            _failure_result(
                "model_budget_exhausted",
                "editing_pipeline",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=str(error),
            ),
            False,
        )
    except (ValueError, FileNotFoundError):
        with SourceCatalog(database) as catalog:
            post_stamp, _, _ = _collect_catalog_evidence_stamp(
                catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
            )
        if post_stamp != frozen_stamp:
            return (
                "terminal",
                _failure_result(
                    "source_evidence_changed",
                    "frozen_check",
                    job=job,
                    ledger=ledger,
                    before_dispatches=before_dispatches,
                    before_hits=before_hits,
                    revision_id=rev_id,
                ),
                False,
            )
        raise

    with SourceCatalog(database) as catalog:
        post_stamp, _, _ = _collect_catalog_evidence_stamp(
            catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
        )
    if post_stamp != frozen_stamp:
        return (
            "terminal",
            _failure_result(
                "source_evidence_changed",
                "frozen_check",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
            ),
            False,
        )

    if edit_res["status"] in ("planned", "rendered"):
        plan_payload = json.loads(Path(edit_res["plan"]).read_text(encoding="utf-8"))
        timing_payload = json.loads(Path(edit_res["timing"]).read_text(encoding="utf-8"))
        dest_plan = output.with_suffix(".edit_plan.json")
        dest_timing = output.with_suffix(".timing.json")
        _publish_artifacts(
            json_outputs={dest_plan: plan_payload, dest_timing: timing_payload},
            preview_source=Path(edit_res["preview"]) if render else None,
            preview_dest=output if render else None,
            state=state,
            state_path=state_path,
            check_cancelled=check_cancelled,
        )
        rev_state["status"] = "published"
        _save_state(rev_state_path, rev_state)
        return (
            "published",
            {
                "status": "rendered" if render else "planned",
                "context_policy": HIERARCHICAL_CONTEXT_POLICY,
                "revision_id": rev_id,
                "revisions_used": rev_index + 1,
                "expanded_scope": bool(active_scope.expanded_block_ids),
                "job": str(job),
                "plan": str(dest_plan),
                "timing": str(dest_timing),
                **({"preview": str(output)} if render else {}),
                "model_dispatches": ledger.total_dispatches,
                "new_model_dispatches": ledger.total_dispatches - before_dispatches,
                "cache_hits": ledger.total_cache_hits - before_hits,
            },
            False,
        )

    e_reason, e_stage, rejected = _classify_editing_failure(edit_res)
    if e_reason in _TERMINAL_DOWNSTREAM_REASONS:
        return (
            "terminal",
            _failure_result(
                e_reason,
                e_stage,
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=edit_res.get("error"),
            ),
            rejected,
        )
    return "expandable", None, rejected


def _run_dialogue_attempt(
    *,
    video: Path,
    audio: Path,
    output: Path,
    database: Path,
    source_id: str,
    audio_id: str,
    job: Path,
    state: Dict[str, Any],
    state_path: Path,
    rev_state: Dict[str, Any],
    rev_state_path: Path,
    rev_id: str,
    rev_index: int,
    attempt_dir: Path,
    manifest: BlockManifest,
    scoped_overview: SourceOverview,
    observations_by_shot: Mapping[str, BlockShotObservation],
    active_scope: SelectionScope,
    snapshot: Mapping[str, Any],
    frozen_stamp: str,
    analysis: Any,
    transcript_id: str,
    transcript_doc: Mapping[str, Any],
    music_window: Mapping[str, Any],
    voice_budget_seconds: float,
    voice_budget_source: str,
    theme: str,
    duration: float,
    chapters: int,
    render: bool,
    interpretation: Optional[Path],
    encoder: Any,
    provider: Any,
    cache_root: Path,
    ledger: RunRequestLedger,
    scene_workers: int,
    before_dispatches: int,
    before_hits: int,
    check_cancelled: Callable[[], None],
) -> Tuple[str, Optional[Dict[str, Any]], bool]:
    """Execute one dialogue+retrieval planning/timing/stem attempt inside a frozen revision."""
    from clipflow.application.dialogue_music_reviews import build_dialogue_music_review, load_music_review
    from clipflow.application.dialogue_reviews import build_dialogue_review
    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review
    from clipflow.application.editing import dialogue_generation
    from clipflow.application.editing.dialogue_timing import build_dialogue_timing_review
    from clipflow.catalog import SourceCatalog
    from clipflow.dialogue import DialogueOption

    with SourceCatalog(database) as catalog:
        scoped_diag = retrieve_scoped_dialogue(
            catalog=catalog,
            source_id=source_id,
            manifest=manifest,
            scope=active_scope,
            transcript_id=transcript_id,
            brief=theme,
            target_duration_seconds=duration,
            voice_budget_seconds=voice_budget_seconds,
            music_context=music_window.get("music_context"),
            provider=provider,
            cache_root=cache_root,
            ledger=ledger,
            revision_id=rev_id,
            check_cancelled=check_cancelled,
            speaker_attribution=transcript_doc.get("speaker_attribution"),
        )
    if scoped_diag.status == "model_budget_exhausted":
        return (
            "terminal",
            _failure_result(
                "model_budget_exhausted",
                "dialogue_retrieval",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=scoped_diag.error,
            ),
            False,
        )
    if scoped_diag.status == "evidence_budget_exceeded":
        return (
            "terminal",
            _failure_result(
                "context_budget_exceeded",
                "dialogue_retrieval",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=scoped_diag.error,
            ),
            False,
        )
    if scoped_diag.status != "candidates_ready" or not scoped_diag.excerpts:
        return "expandable", None, False

    moments_dir = attempt_dir / "moments"
    retrieval_meta = {
        "catalog_path": str(database),
        "transcript_ids": [transcript_id],
        "keywords": None,
        "brief": theme,
        "target_duration_seconds": duration,
        "voice_budget_seconds": voice_budget_seconds,
        "voice_budget_source": voice_budget_source,
        "music_context": music_window.get("music_context"),
        "scope_selection_id": active_scope.selection_id,
        "active_block_ids": list(active_scope.active_block_ids),
    }
    preselected = {
        "status": "candidates_ready",
        "evidence_mode": "scoped_blocks",
        "queries": [],
        "evidence": scoped_diag.evidence or {"status": "ready", "windows": [], "omitted_windows": 0},
        "scope": active_scope.selection_id,
        "page_count": scoped_diag.page_count,
        "pages_dispatched": scoped_diag.pages_dispatched,
        "windows_total": scoped_diag.windows_total,
        "excerpts": scoped_diag.excerpts,
    }
    moments_res = build_dialogue_review(
        video,
        analysis,
        moments_dir,
        provider=ledger.provider_for(
            provider, stage="dialogue_moments", revision_id=rev_id, check_cancelled=check_cancelled
        ),
        cache_root=attempt_dir / "cache",
        max_model_requests=min(
            100, max(0, ledger.remaining_requests() + _child_attempt_count(moments_dir / "state.json"))
        ),
        max_duration=min(20, duration),
        retrieval=retrieval_meta,
        check_cancelled=check_cancelled,
        preselected_retrieval=preselected,
        **(
            {"speaker_attribution": transcript_doc["speaker_attribution"]}
            if transcript_doc.get("speaker_attribution") is not None
            else {}
        ),
    )
    if moments_res["status"] != "review_ready" or moments_res["moment_count"] == 0:
        return "expandable", None, False

    stories_dir = attempt_dir / "stories"
    try:
        stories_res = build_dialogue_story_review(
            moments_res["report"],
            theme,
            stories_dir,
            provider=ledger.provider_for(
                provider, stage="dialogue_stories", revision_id=rev_id, check_cancelled=check_cancelled
            ),
            cache_root=attempt_dir / "cache",
            max_model_requests=min(
                100, max(0, ledger.remaining_requests() + _child_attempt_count(stories_dir / "state.json"))
            ),
            overview_context=build_compact_overview_map(scoped_overview),
        )
    except ModelBudgetExhaustedError as error:
        return (
            "terminal",
            _failure_result(
                "model_budget_exhausted",
                "stories",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=str(error),
            ),
            False,
        )
    if stories_res["status"] == "budget_exhausted":
        return (
            "terminal",
            _failure_result(
                "model_budget_exhausted",
                "stories",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
            ),
            False,
        )
    if stories_res["status"] != "review_ready":
        return "expandable", None, False

    fit_dir = attempt_dir / "fit"
    try:
        fit_res = build_dialogue_music_review(
            stories_res["report"],
            audio,
            music_window["start"],
            music_window["end"],
            fit_dir,
            provider=ledger.provider_for(
                provider, stage="dialogue_music_fit", revision_id=rev_id, check_cancelled=check_cancelled
            ),
            cache_root=attempt_dir / "cache",
            interpretation_path=interpretation,
            max_model_requests=min(
                100, max(0, ledger.remaining_requests() + _child_attempt_count(fit_dir / "state.json"))
            ),
            check_cancelled=check_cancelled,
        )
    except ModelBudgetExhaustedError as error:
        return (
            "terminal",
            _failure_result(
                "model_budget_exhausted",
                "music_fit",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=str(error),
            ),
            False,
        )
    if fit_res["status"] == "budget_exhausted":
        return (
            "terminal",
            _failure_result(
                "model_budget_exhausted",
                "music_fit",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
            ),
            False,
        )
    if fit_res["status"] != "review_ready":
        return "expandable", None, False

    fit_data, story_loaded, _ = load_music_review(Path(fit_res["report"]), audio)
    chosen_idx = fit_data["fit"]["selected_proposal"]
    if chosen_idx is None:
        chosen_idx = next(
            (
                a["proposal_index"]
                for a in fit_data["fit"]["assessments"]
                if a["verdict"] != "reject" and a["region_start"] is not None
            ),
            None,
        )
    if chosen_idx is None:
        return "expandable", None, False

    story_report_json = json.loads(Path(stories_res["report"]).read_text(encoding="utf-8"))
    voice_script = _extract_voice_script_for_proposal(story_report_json, chosen_idx)
    prepared_outline_path = attempt_dir / "prepared_outline.json"
    macro_res = plan_hierarchical_outline(
        overview=scoped_overview,
        observations_by_shot=observations_by_shot,
        brief=theme,
        duration=duration,
        chapter_count=chapters,
        provider=provider,
        cache_root=cache_root,
        ledger=ledger,
        music_context=music_window.get("music_context"),
        voice_script=voice_script,
        output_path=None if prepared_outline_path.exists() else prepared_outline_path,
        revision_id=rev_id,
        check_cancelled=check_cancelled,
    )
    if macro_res.status != "ready":
        m_reason, m_stage = _classify_macro_failure(macro_res)
        if m_reason in _TERMINAL_DOWNSTREAM_REASONS:
            return (
                "terminal",
                _failure_result(
                    m_reason,
                    m_stage,
                    job=job,
                    ledger=ledger,
                    before_dispatches=before_dispatches,
                    before_hits=before_hits,
                    revision_id=rev_id,
                    error=macro_res.error,
                ),
                False,
            )
        return "expandable", None, False

    joint_dir = attempt_dir / "joint"
    try:
        joint_res = build_dialogue_timing_review(
            fit_res["report"],
            audio,
            chosen_idx,
            database,
            joint_dir,
            provider=ledger.provider_for(
                provider, stage="dialogue_joint_timing", revision_id=rev_id, check_cancelled=check_cancelled
            ),
            max_model_requests=min(
                100, max(0, ledger.remaining_requests() + _child_attempt_count(joint_dir / "state.json"))
            ),
            encoder=encoder,
            render=False,
            chapter_count=chapters,
            check_cancelled=check_cancelled,
            scene_workers=scene_workers,
            prepared_outline_path=prepared_outline_path,
        )
    except ModelBudgetExhaustedError as error:
        return (
            "terminal",
            _failure_result(
                "model_budget_exhausted",
                "joint_timing",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
                error=str(error),
            ),
            False,
        )
    except (ValueError, FileNotFoundError):
        with SourceCatalog(database) as catalog:
            post_stamp, _, _ = _collect_catalog_evidence_stamp(
                catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
            )
        if post_stamp != frozen_stamp:
            return (
                "terminal",
                _failure_result(
                    "source_evidence_changed",
                    "frozen_check",
                    job=job,
                    ledger=ledger,
                    before_dispatches=before_dispatches,
                    before_hits=before_hits,
                    revision_id=rev_id,
                ),
                False,
            )
        raise

    with SourceCatalog(database) as catalog:
        post_stamp, _, _ = _collect_catalog_evidence_stamp(
            catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
        )
    if post_stamp != frozen_stamp:
        return (
            "terminal",
            _failure_result(
                "source_evidence_changed",
                "frozen_check",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=rev_id,
            ),
            False,
        )

    if joint_res["status"] != "review_ready":
        j_reason, j_stage, rejected = _classify_editing_failure(joint_res)
        if j_reason in _TERMINAL_DOWNSTREAM_REASONS:
            return (
                "terminal",
                _failure_result(
                    j_reason,
                    j_stage,
                    job=job,
                    ledger=ledger,
                    before_dispatches=before_dispatches,
                    before_hits=before_hits,
                    revision_id=rev_id,
                    error=joint_res.get("error"),
                ),
                rejected,
            )
        return "expandable", None, rejected

    joint_path = Path(joint_res["report"])
    joint_data = json.loads(joint_path.read_text(encoding="utf-8"))
    by_opt = {m["option"]["cue_id"]: m["option"] for m in story_loaded["moments"]}
    options = [DialogueOption(**by_opt[v["cue_id"]]) for v in joint_data["voices"]]
    isolated_file = attempt_dir / "isolated.json"
    if isolated_file.exists():
        isolated = json.loads(isolated_file.read_text(encoding="utf-8"))
    else:
        isolated = dialogue_generation.isolate_verified_dialogue_stems(
            options, attempt_dir, check_cancelled=check_cancelled, joint_sha256=_file_sha256(joint_path)
        )
        write_json_atomic(isolated_file, isolated, ensure_ascii=False, overwrite=False)

    plan, diag_report = dialogue_generation.build_verified_dialogue_package(
        directory=attempt_dir,
        joint_data=joint_data,
        isolated=isolated,
        source_id=source_id,
        audio_id=audio_id,
        index=chosen_idx,
        selected_proposal=fit_data["fit"]["selected_proposal"],
        retrieval=retrieval_meta,
        voice_budget_seconds=voice_budget_seconds,
        moments_report=moments_res["report"],
        stories_report=stories_res["report"],
        fit_report=fit_res["report"],
        joint_report=joint_res["report"],
    )
    preview_src: Optional[Path] = None
    if render:
        preview_src = attempt_dir / "preview.mp4"
        if not preview_src.exists():
            dialogue_generation.render_dialogue_preview(plan, preview_src)

    dest_plan = output.with_suffix(".edit_plan.json")
    dest_timing = output.with_suffix(".timing.json")
    dest_diag = output.with_suffix(".dialogue.json")
    _publish_artifacts(
        json_outputs={
            dest_plan: plan.model_dump(),
            dest_timing: joint_data["timing"],
            dest_diag: diag_report,
        },
        preview_source=preview_src,
        preview_dest=output if render else None,
        state=state,
        state_path=state_path,
        check_cancelled=check_cancelled,
    )
    rev_state["status"] = "published"
    _save_state(rev_state_path, rev_state)
    return (
        "published",
        {
            "status": "rendered" if render else "planned",
            "context_policy": HIERARCHICAL_CONTEXT_POLICY,
            "revision_id": rev_id,
            "revisions_used": rev_index + 1,
            "expanded_scope": bool(active_scope.expanded_block_ids),
            "job": str(job),
            "plan": str(dest_plan),
            "timing": str(dest_timing),
            "dialogue_report": str(dest_diag),
            **({"preview": str(output)} if render else {}),
            "model_dispatches": ledger.total_dispatches,
            "new_model_dispatches": ledger.total_dispatches - before_dispatches,
            "cache_hits": ledger.total_cache_hits - before_hits,
        },
        False,
    )


def run_hierarchical_edit(
    video_path: Union[Path, str],
    audio_path: Union[Path, str],
    output_path: Union[Path, str],
    *,
    provider: Any,
    catalog_path: Union[Path, str],
    theme: str = DEFAULT_TARGET_THEME,
    duration: float = DEFAULT_EDIT_SECONDS,
    max_model_dispatches: int = 0,
    interpretation_path: Optional[Union[Path, str]] = None,
    render: bool = False,
    progress: Optional[Callable[[float, str], None]] = None,
    encoder: Optional[Any] = None,
    dialogue: bool = False,
    transcript_path: Optional[Union[Path, str]] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    dialogue_retrieval: bool = False,
    voice_budget_seconds: Optional[float] = None,
    dialogue_keywords: Optional[Any] = None,
    scene_workers: int = 1,
    description_workers: int = 1,
    min_hold: float = DEFAULT_MIN_HOLD_SECONDS,
    recipe: BlockRecipe = DEFAULT_BLOCK_RECIPE,
) -> Dict[str, Any]:
    """Plan and optionally render an edit via bounded hierarchical context and frozen revisions."""
    from clipflow.application.editing import dialogue_generation
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.application.sources.indexing import index_source
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.catalog.cache import description_lock
    from clipflow.contracts.speech import SpeechAnalysis
    from clipflow.dialogue import save_transcript

    check = check_cancelled or (lambda: None)
    video, audio, output, database, interpretation, encoder, budget = _validate_hierarchical_inputs(
        video_path,
        audio_path,
        output_path,
        catalog_path,
        theme=theme,
        duration=duration,
        max_model_dispatches=max_model_dispatches,
        interpretation_path=interpretation_path,
        encoder=encoder,
        dialogue=dialogue,
        transcript_path=transcript_path,
        dialogue_retrieval=dialogue_retrieval,
        voice_budget_seconds=voice_budget_seconds,
        dialogue_keywords=dialogue_keywords,
        description_workers=description_workers,
        min_hold=min_hold,
        check_cancelled=check,
    )
    report = progress or (lambda _pct, _msg: None)
    source_id, audio_id = fingerprint_source(video), fingerprint_source(audio)
    chapters = min(8, max(1, math.ceil(duration / 10)))
    job = output.with_suffix(".catalog-job")
    job.mkdir(parents=True, exist_ok=True)
    if (job / "preparation.json").exists() and not (job / "hierarchical_state.json").exists():
        raise ValueError("Cannot mix legacy catalog job artifacts with hierarchical-context-v1")

    voice_budget_source = "explicit" if voice_budget_seconds is not None else "default_max_8_seconds"
    identity: Dict[str, Any] = {
        "policy": HIERARCHICAL_CONTEXT_POLICY,
        "source_id": source_id,
        "audio_id": audio_id,
        "source": str(video),
        "audio": str(audio),
        "catalog": str(database),
        "theme": theme.strip(),
        "duration": float(duration),
        "chapters": chapters,
        "min_hold": float(min_hold),
        "provider": provider.name,
        "model": provider.model,
        "dialogue": bool(dialogue),
        "dialogue_retrieval": bool(dialogue_retrieval),
    }
    if dialogue:
        identity.update(
            transcript_sha256=_file_sha256(transcript_path) if transcript_path else None,
            voice_budget_seconds=budget,
            voice_budget_source=voice_budget_source,
        )

    state_path = job / "hierarchical_state.json"
    if state_path.is_symlink():
        raise ValueError("Hierarchical job state must not be a symlink")

    with description_lock(state_path):
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("identity") != identity:
                raise ValueError("Hierarchical job configuration changed; use a new output")
        else:
            state = {
                "version": 1,
                "context_policy": HIERARCHICAL_CONTEXT_POLICY,
                "identity": identity,
                "indexed_analysis_id": None,
                "transcript_id": None,
                "published": {},
                "active_revision": 0,
            }
            _save_state(state_path, state)

        with RunRequestLedger.open(
            job / "run_ledger.json",
            identity=identity,
            max_requests=max_model_dispatches,
        ) as ledger:
            before_dispatches = ledger.total_dispatches
            before_hits = ledger.total_cache_hits

            if _verify_published_outputs(state):
                plan_path = output.with_suffix(".edit_plan.json")
                timing_path = output.with_suffix(".timing.json")
                dialogue_report_path = output.with_suffix(".dialogue.json")
                resumed: Dict[str, Any] = {
                    "status": "rendered" if render else "planned",
                    "context_policy": HIERARCHICAL_CONTEXT_POLICY,
                    "job": str(job),
                    "plan": str(plan_path),
                    "timing": str(timing_path),
                    "revision_id": f"rev-{state.get('active_revision', 0)}",
                    "model_dispatches": ledger.total_dispatches,
                    "new_model_dispatches": 0,
                    "cache_hits": 0,
                }
                if dialogue and dialogue_report_path.is_file():
                    resumed["dialogue_report"] = str(dialogue_report_path)
                if render and output.is_file():
                    resumed["preview"] = str(output)
                return resumed

            report(5, "Loading hierarchical source catalog")
            check()
            snapshot = None
            if database.is_file():
                with SourceCatalog(database) as catalog:
                    snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
            if snapshot is None:
                if state.get("indexed_analysis_id") is not None:
                    return _failure_result(
                        "source_evidence_changed",
                        "catalog",
                        job=job,
                        ledger=ledger,
                        before_dispatches=before_dispatches,
                        before_hits=before_hits,
                    )
                index_source(video, database)
                with SourceCatalog(database) as catalog:
                    snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
            if snapshot is None or Path(snapshot["source_path"]).resolve() != video:
                return _failure_result(
                    "source_evidence_changed",
                    "catalog",
                    job=job,
                    ledger=ledger,
                    before_dispatches=before_dispatches,
                    before_hits=before_hits,
                )
            if state.get("indexed_analysis_id") is None:
                state["indexed_analysis_id"] = snapshot["analysis_id"]
                _save_state(state_path, state)
            elif state["indexed_analysis_id"] != snapshot["analysis_id"]:
                return _failure_result(
                    "source_evidence_changed",
                    "catalog",
                    job=job,
                    ledger=ledger,
                    before_dispatches=before_dispatches,
                    before_hits=before_hits,
                )

            transcript_id: Optional[str] = state.get("transcript_id")
            analysis = None
            tdoc: Dict[str, Any] = {}
            music_window: Dict[str, Any] = {}
            if dialogue:
                transcript_file = job / "transcript.json"
                if transcript_file.exists():
                    tdoc = json.loads(transcript_file.read_text(encoding="utf-8"))
                else:
                    tdoc = dialogue_generation.load_or_transcribe_dialogue_document(
                        video,
                        Path(transcript_path).resolve() if transcript_path else None,
                        cache_dir=job / "dialogue-cache",
                        source_path_str=source_id,
                        check_cancelled=check,
                    )
                    write_json_atomic(transcript_file, tdoc, ensure_ascii=False, overwrite=False)
                analysis = SpeechAnalysis.model_validate(tdoc)
                with SourceCatalog(database) as catalog:
                    saved_tid = save_transcript(catalog.connection, source_id, analysis)
                if transcript_id is not None and transcript_id != saved_tid:
                    return _failure_result(
                        "source_evidence_changed",
                        "transcript",
                        job=job,
                        ledger=ledger,
                        before_dispatches=before_dispatches,
                        before_hits=before_hits,
                    )
                if transcript_id is None:
                    transcript_id = saved_tid
                    state["transcript_id"] = saved_tid
                    _save_state(state_path, state)

                window_file = job / "music_window.json"
                if window_file.exists():
                    music_window = json.loads(window_file.read_text(encoding="utf-8"))
                else:
                    music_window = dialogue_generation.measure_dialogue_music_window(
                        audio, duration, include_music_context=True
                    )
                    write_json_atomic(window_file, music_window, ensure_ascii=False, overwrite=False)

            cache_root = job / "source-context-cache"
            tail_reserve = 3 if not dialogue else 5
            saw_confirmed_rejection = False
            saw_relevant_scope = False
            saw_incomplete_overview = False
            last_active_blocks: Tuple[str, ...] = ()
            manifest: Optional[BlockManifest] = None
            manifest_shots: List[ManifestShot] = []
            ready_ids: Set[str] = set()

            for rev_index in range(MAX_PLANNING_REVISIONS):
                rev_id = f"rev-{rev_index}"
                rev_dir = job / "revisions" / rev_id
                rev_dir.mkdir(parents=True, exist_ok=True)
                rev_state_path = rev_dir / "revision_state.json"
                rev_state: Dict[str, Any] = (
                    json.loads(rev_state_path.read_text(encoding="utf-8"))
                    if rev_state_path.exists()
                    else {"revision_id": rev_id, "status": "preparing", "freeze": None, "expanded": False}
                )
                if not rev_state_path.exists():
                    _save_state(rev_state_path, rev_state)

                if rev_state["status"] == "closed_insufficient":
                    last_active_blocks = tuple(
                        str(item) for item in rev_state.get("last_active_block_ids", ())
                    )
                    saw_confirmed_rejection = saw_confirmed_rejection or bool(
                        rev_state.get("saw_confirmed_rejection")
                    )
                    saw_relevant_scope = saw_relevant_scope or bool(rev_state.get("freeze"))
                    continue

                with SourceCatalog(database) as catalog:
                    snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
                    if snapshot is None or snapshot["analysis_id"] != state["indexed_analysis_id"]:
                        return _failure_result(
                            "source_evidence_changed",
                            "catalog",
                            job=job,
                            ledger=ledger,
                            before_dispatches=before_dispatches,
                            before_hits=before_hits,
                            revision_id=rev_id,
                        )
                    stamp, ready_count, ready_ids = _collect_catalog_evidence_stamp(
                        catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
                    )
                    if stamp is None:
                        return _failure_result(
                            "source_evidence_changed",
                            "catalog",
                            job=job,
                            ledger=ledger,
                            before_dispatches=before_dispatches,
                            before_hits=before_hits,
                            revision_id=rev_id,
                        )
                    _, manifest, manifest_shots, observations_by_shot = (
                        _resolve_frozen_manifest_and_observations(
                            catalog=catalog,
                            source_id=source_id,
                            analysis_version=SOURCE_ANALYSIS_VERSION,
                            transcript_id=transcript_id,
                            recipe=recipe,
                        )
                    )

                if rev_state["status"] == "preparing":
                    state["active_revision"] = rev_index
                    _save_state(state_path, state)
                    report(15 if rev_index == 0 else 25, f"Preparing source overview ({rev_id})")

                    if rev_index == 1:
                        target_blocks = last_active_blocks or tuple(b.block_id for b in manifest.blocks)
                        wave_res = prepare_scoped_description_wave(
                            video_path=video,
                            catalog_path=database,
                            manifest=manifest,
                            shots=manifest_shots,
                            ready_shot_ids=ready_ids,
                            active_block_ids=target_blocks,
                            scope_id=f"{rev_id}-adaptive",
                            revision_id=rev_id,
                            wave_index=0,
                            manifest_path=rev_dir / "wave_0_manifest.json",
                            review_path=rev_dir / "wave_0_review.html",
                            provider=provider,
                            ledger=ledger,
                            min_hold=min_hold,
                            batch_size=DEFAULT_PREPARATION_BATCH_SHOTS,
                            shot_batch_size=DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE,
                            description_workers=description_workers,
                            min_remaining_after=tail_reserve,
                            check_cancelled=check,
                        )
                        if wave_res.status == "no_eligible_shots":
                            wave_res = prepare_scoped_description_wave(
                                video_path=video,
                                catalog_path=database,
                                manifest=manifest,
                                shots=manifest_shots,
                                ready_shot_ids=ready_ids,
                                active_block_ids=tuple(b.block_id for b in manifest.blocks),
                                scope_id=f"{rev_id}-adaptive-all",
                                revision_id=rev_id,
                                wave_index=1,
                                manifest_path=rev_dir / "wave_1_manifest.json",
                                review_path=rev_dir / "wave_1_review.html",
                                provider=provider,
                                ledger=ledger,
                                min_hold=min_hold,
                                batch_size=DEFAULT_PREPARATION_BATCH_SHOTS,
                                shot_batch_size=DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE,
                                description_workers=description_workers,
                                min_remaining_after=tail_reserve,
                                check_cancelled=check,
                            )
                        if wave_res.status == "model_budget_exhausted":
                            return _failure_result(
                                "model_budget_exhausted",
                                "preparation",
                                job=job,
                                ledger=ledger,
                                before_dispatches=before_dispatches,
                                before_hits=before_hits,
                                revision_id=rev_id,
                                error=wave_res.error,
                            )
                        with SourceCatalog(database) as catalog:
                            snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
                            if snapshot is None:
                                return _failure_result(
                                    "source_evidence_changed",
                                    "preparation",
                                    job=job,
                                    ledger=ledger,
                                    before_dispatches=before_dispatches,
                                    before_hits=before_hits,
                                    revision_id=rev_id,
                                )
                            stamp, ready_count, ready_ids = _collect_catalog_evidence_stamp(
                                catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
                            )
                            if stamp is None:
                                return _failure_result(
                                    "source_evidence_changed",
                                    "preparation",
                                    job=job,
                                    ledger=ledger,
                                    before_dispatches=before_dispatches,
                                    before_hits=before_hits,
                                    revision_id=rev_id,
                                )

                    overview_obj, scope, ov_err = _build_overview_and_select(
                        database=database,
                        source_id=source_id,
                        analysis_version=SOURCE_ANALYSIS_VERSION,
                        theme=theme,
                        provider=provider,
                        cache_root=cache_root,
                        ledger=ledger,
                        transcript_id=transcript_id,
                        recipe=recipe,
                        rev_id=rev_id,
                        job=job,
                        before_dispatches=before_dispatches,
                        before_hits=before_hits,
                        check_cancelled=check,
                    )
                    if ov_err is not None:
                        return ov_err
                    assert overview_obj is not None

                    if rev_index == 0 and scope is None and not dialogue and ready_count == 0:
                        boot_wave = prepare_scoped_description_wave(
                            video_path=video,
                            catalog_path=database,
                            manifest=overview_obj.manifest,
                            shots=manifest_shots,
                            ready_shot_ids=ready_ids,
                            active_block_ids=tuple(b.block_id for b in overview_obj.manifest.blocks),
                            scope_id=f"{rev_id}-bootstrap",
                            revision_id=rev_id,
                            wave_index=0,
                            manifest_path=rev_dir / "wave_bootstrap_manifest.json",
                            review_path=rev_dir / "wave_bootstrap_review.html",
                            provider=provider,
                            ledger=ledger,
                            min_hold=min_hold,
                            batch_size=DEFAULT_PREPARATION_BATCH_SHOTS,
                            shot_batch_size=DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE,
                            description_workers=description_workers,
                            min_remaining_after=tail_reserve,
                            check_cancelled=check,
                        )
                        if boot_wave.status == "model_budget_exhausted":
                            return _failure_result(
                                "model_budget_exhausted",
                                "preparation",
                                job=job,
                                ledger=ledger,
                                before_dispatches=before_dispatches,
                                before_hits=before_hits,
                                revision_id=rev_id,
                                error=boot_wave.error,
                            )
                        if boot_wave.status == "described":
                            with SourceCatalog(database) as catalog:
                                snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
                                if snapshot is None:
                                    return _failure_result(
                                        "source_evidence_changed",
                                        "preparation",
                                        job=job,
                                        ledger=ledger,
                                        before_dispatches=before_dispatches,
                                        before_hits=before_hits,
                                        revision_id=rev_id,
                                    )
                                stamp, ready_count, ready_ids = _collect_catalog_evidence_stamp(
                                    catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
                                )
                                if stamp is None:
                                    return _failure_result(
                                        "source_evidence_changed",
                                        "preparation",
                                        job=job,
                                        ledger=ledger,
                                        before_dispatches=before_dispatches,
                                        before_hits=before_hits,
                                        revision_id=rev_id,
                                    )
                            overview_obj, scope, ov_err = _build_overview_and_select(
                                database=database,
                                source_id=source_id,
                                analysis_version=SOURCE_ANALYSIS_VERSION,
                                theme=theme,
                                provider=provider,
                                cache_root=cache_root,
                                ledger=ledger,
                                transcript_id=transcript_id,
                                recipe=recipe,
                                rev_id=rev_id,
                                job=job,
                                before_dispatches=before_dispatches,
                                before_hits=before_hits,
                                check_cancelled=check,
                            )
                            if ov_err is not None:
                                return ov_err
                            assert overview_obj is not None

                    if scope is None:
                        if any(b.status == "unexplored" for b in overview_obj.blocks):
                            saw_incomplete_overview = True
                        reason = _diagnose_insufficient_reason(
                            manifest=overview_obj.manifest,
                            manifest_shots=manifest_shots,
                            ready_shot_ids=ready_ids,
                            active_block_ids=(),
                            saw_confirmed_rejection=saw_confirmed_rejection,
                            saw_relevant_scope=False,
                            saw_incomplete_overview=saw_incomplete_overview,
                            min_hold=min_hold,
                        )
                        rev_state["status"] = "closed_insufficient"
                        _save_state(rev_state_path, rev_state)
                        return _failure_result(
                            reason,
                            "selection",
                            job=job,
                            ledger=ledger,
                            before_dispatches=before_dispatches,
                            before_hits=before_hits,
                            revision_id=rev_id,
                        )

                    saw_relevant_scope = True
                    if rev_index == 0 and _scoped_capacity_needs_wave(
                        overview_obj.manifest,
                        manifest_shots,
                        ready_ids,
                        scope.active_block_ids,
                        duration=duration,
                        chapters=chapters,
                        min_hold=min_hold,
                    ):
                        wave_res = prepare_scoped_description_wave(
                            video_path=video,
                            catalog_path=database,
                            manifest=overview_obj.manifest,
                            shots=manifest_shots,
                            ready_shot_ids=ready_ids,
                            active_block_ids=scope.active_block_ids,
                            scope_id=scope.selection_id,
                            revision_id=rev_id,
                            wave_index=0,
                            manifest_path=rev_dir / "wave_0_manifest.json",
                            review_path=rev_dir / "wave_0_review.html",
                            provider=provider,
                            ledger=ledger,
                            min_hold=min_hold,
                            batch_size=DEFAULT_PREPARATION_BATCH_SHOTS,
                            shot_batch_size=DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE,
                            description_workers=description_workers,
                            min_remaining_after=tail_reserve,
                            check_cancelled=check,
                        )
                        if wave_res.status == "model_budget_exhausted":
                            return _failure_result(
                                "model_budget_exhausted",
                                "preparation",
                                job=job,
                                ledger=ledger,
                                before_dispatches=before_dispatches,
                                before_hits=before_hits,
                                revision_id=rev_id,
                                error=wave_res.error,
                            )
                        if wave_res.status == "described":
                            with SourceCatalog(database) as catalog:
                                snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
                                if snapshot is None:
                                    return _failure_result(
                                        "source_evidence_changed",
                                        "preparation",
                                        job=job,
                                        ledger=ledger,
                                        before_dispatches=before_dispatches,
                                        before_hits=before_hits,
                                        revision_id=rev_id,
                                    )
                                stamp, ready_count, ready_ids = _collect_catalog_evidence_stamp(
                                    catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
                                )
                                if stamp is None:
                                    return _failure_result(
                                        "source_evidence_changed",
                                        "preparation",
                                        job=job,
                                        ledger=ledger,
                                        before_dispatches=before_dispatches,
                                        before_hits=before_hits,
                                        revision_id=rev_id,
                                    )
                            overview_obj, refreshed_scope, ov_err = _build_overview_and_select(
                                database=database,
                                source_id=source_id,
                                analysis_version=SOURCE_ANALYSIS_VERSION,
                                theme=theme,
                                provider=provider,
                                cache_root=cache_root,
                                ledger=ledger,
                                transcript_id=transcript_id,
                                recipe=recipe,
                                rev_id=rev_id,
                                job=job,
                                before_dispatches=before_dispatches,
                                before_hits=before_hits,
                                check_cancelled=check,
                            )
                            if ov_err is not None:
                                return ov_err
                            assert overview_obj is not None
                            if refreshed_scope is not None:
                                scope = refreshed_scope

                    rev_state["freeze"] = {
                        "analysis_id": snapshot["analysis_id"],
                        "descriptions_stamp": stamp,
                        "manifest_id": overview_obj.manifest.manifest_id,
                        "overview_digest": overview_obj.overview_digest,
                        "scope": _scope_to_dict(scope),
                    }
                    rev_state["status"] = "frozen"
                    _save_state(rev_state_path, rev_state)

                raw_freeze = rev_state["freeze"]
                assert isinstance(raw_freeze, dict)
                freeze: Dict[str, Any] = raw_freeze
                initial_scope = _scope_from_dict(freeze["scope"])
                saw_relevant_scope = True

                for attempt_idx in (0, 1):
                    check()
                    if attempt_idx == 0 and rev_state.get("attempt_0_done"):
                        continue
                    if attempt_idx == 1 and not rev_state.get("expanded"):
                        break
                    current_scope = (
                        initial_scope if attempt_idx == 0 else _scope_from_dict(freeze["expanded_scope"])
                    )
                    with SourceCatalog(database) as catalog:
                        snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
                        if snapshot is None:
                            return _failure_result(
                                "source_evidence_changed",
                                "frozen_check",
                                job=job,
                                ledger=ledger,
                                before_dispatches=before_dispatches,
                                before_hits=before_hits,
                                revision_id=rev_id,
                            )
                        cur_stamp, _, ready_ids = _collect_catalog_evidence_stamp(
                            catalog=catalog, snapshot=snapshot, catalog_dir=database.parent
                        )
                        if cur_stamp != freeze["descriptions_stamp"]:
                            return _failure_result(
                                "source_evidence_changed",
                                "frozen_check",
                                job=job,
                                ledger=ledger,
                                before_dispatches=before_dispatches,
                                before_hits=before_hits,
                                revision_id=rev_id,
                            )
                        _, manifest, manifest_shots, observations_by_shot = (
                            _resolve_frozen_manifest_and_observations(
                                catalog=catalog,
                                source_id=source_id,
                                analysis_version=SOURCE_ANALYSIS_VERSION,
                                transcript_id=transcript_id,
                                recipe=recipe,
                            )
                        )
                        ov_frozen = prepare_source_overview(
                            catalog=catalog,
                            source_id=source_id,
                            analysis_version=SOURCE_ANALYSIS_VERSION,
                            provider=provider,
                            cache_root=cache_root,
                            ledger=ledger,
                            transcript_id=transcript_id,
                            recipe=recipe,
                            revision_id=rev_id,
                            check_cancelled=check,
                        )
                    if ov_frozen.status != "ready" or ov_frozen.overview is None:
                        return _failure_result(
                            "overview_incomplete",
                            "overview",
                            job=job,
                            ledger=ledger,
                            before_dispatches=before_dispatches,
                            before_hits=before_hits,
                            revision_id=rev_id,
                            error=ov_frozen.error,
                        )

                    last_active_blocks = current_scope.active_block_ids
                    attempt_dir = rev_dir / f"attempt-{attempt_idx}"
                    attempt_dir.mkdir(parents=True, exist_ok=True)
                    scoped_overview = _scoped_overview_view(ov_frozen.overview, current_scope)
                    report(
                        45 + attempt_idx * 10, f"Planning hierarchical edit ({rev_id} attempt {attempt_idx})"
                    )

                    if not dialogue:
                        outcome, payload, rejected = _run_visual_attempt(
                            video=video,
                            audio=audio,
                            output=output,
                            database=database,
                            job=job,
                            state=state,
                            state_path=state_path,
                            rev_state=rev_state,
                            rev_state_path=rev_state_path,
                            rev_id=rev_id,
                            rev_index=rev_index,
                            attempt_dir=attempt_dir,
                            scoped_overview=scoped_overview,
                            observations_by_shot=observations_by_shot,
                            active_scope=current_scope,
                            snapshot=snapshot,
                            frozen_stamp=freeze["descriptions_stamp"],
                            theme=theme,
                            duration=duration,
                            chapters=chapters,
                            render=render,
                            interpretation=interpretation,
                            encoder=encoder,
                            provider=provider,
                            cache_root=cache_root,
                            ledger=ledger,
                            scene_workers=scene_workers,
                            before_dispatches=before_dispatches,
                            before_hits=before_hits,
                            check_cancelled=check,
                        )
                    else:
                        assert transcript_id is not None and analysis is not None
                        outcome, payload, rejected = _run_dialogue_attempt(
                            video=video,
                            audio=audio,
                            output=output,
                            database=database,
                            source_id=source_id,
                            audio_id=audio_id,
                            job=job,
                            state=state,
                            state_path=state_path,
                            rev_state=rev_state,
                            rev_state_path=rev_state_path,
                            rev_id=rev_id,
                            rev_index=rev_index,
                            attempt_dir=attempt_dir,
                            manifest=manifest,
                            scoped_overview=scoped_overview,
                            observations_by_shot=observations_by_shot,
                            active_scope=current_scope,
                            snapshot=snapshot,
                            frozen_stamp=freeze["descriptions_stamp"],
                            analysis=analysis,
                            transcript_id=transcript_id,
                            transcript_doc=tdoc,
                            music_window=music_window,
                            voice_budget_seconds=budget,
                            voice_budget_source=voice_budget_source,
                            theme=theme,
                            duration=duration,
                            chapters=chapters,
                            render=render,
                            interpretation=interpretation,
                            encoder=encoder,
                            provider=provider,
                            cache_root=cache_root,
                            ledger=ledger,
                            scene_workers=scene_workers,
                            before_dispatches=before_dispatches,
                            before_hits=before_hits,
                            check_cancelled=check,
                        )

                    if rejected:
                        saw_confirmed_rejection = True
                    if outcome == "published":
                        assert payload is not None
                        return payload
                    if outcome == "terminal":
                        assert payload is not None
                        rev_state["status"] = "failed"
                        _save_state(rev_state_path, rev_state)
                        return payload

                    if attempt_idx == 0 and not rev_state.get("expanded"):
                        rev_state["attempt_0_done"] = True
                        try:
                            expanded_scope = expand_selection_scope(
                                initial_scope,
                                manifest,
                                reason="insufficient_initial_scope_capacity",
                            )
                        except ValueError:
                            _save_state(rev_state_path, rev_state)
                            break
                        freeze["expanded_scope"] = _scope_to_dict(expanded_scope)
                        rev_state["expanded"] = True
                        _save_state(rev_state_path, rev_state)
                        continue
                    break

                rev_state["status"] = "closed_insufficient"
                rev_state["last_active_block_ids"] = list(last_active_blocks)
                rev_state["saw_confirmed_rejection"] = saw_confirmed_rejection
                _save_state(rev_state_path, rev_state)

                assert manifest is not None
                if rev_index + 1 >= MAX_PLANNING_REVISIONS:
                    break
                if not _has_undescribed_eligible_shots(
                    manifest,
                    manifest_shots,
                    ready_ids,
                    [b.block_id for b in manifest.blocks],
                    min_hold=min_hold,
                ):
                    break

            assert manifest is not None
            final_reason = _diagnose_insufficient_reason(
                manifest=manifest,
                manifest_shots=manifest_shots,
                ready_shot_ids=ready_ids,
                active_block_ids=last_active_blocks,
                saw_confirmed_rejection=saw_confirmed_rejection,
                saw_relevant_scope=saw_relevant_scope,
                saw_incomplete_overview=saw_incomplete_overview,
                min_hold=min_hold,
            )
            return _failure_result(
                final_reason,
                "revisions",
                job=job,
                ledger=ledger,
                before_dispatches=before_dispatches,
                before_hits=before_hits,
                revision_id=f"rev-{state.get('active_revision', 0)}",
            )
