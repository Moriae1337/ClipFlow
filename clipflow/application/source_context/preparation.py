"""Adaptive bounded scene-description preparation and pilot SQLite catalog backups."""

from __future__ import annotations

import json
import math
import os
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

from clipflow.application.source_context.models import BlockManifest, ManifestShot
from clipflow.application.source_context.run import ModelBudgetExhaustedError, RunRequestLedger
from clipflow.application.source_context.selection import resolve_scope_records
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning.defaults import DEFAULT_MIN_HOLD_SECONDS

DEFAULT_PREPARATION_BATCH_SHOTS = 20
DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE = 5
SELECTION_MANIFEST_VERSION = 1


@dataclass(frozen=True)
class ScopedDescriptionWaveResult:
    """Outcome of one bounded adaptive scene-description preparation wave."""

    status: Literal[
        "described",
        "reused_manifest",
        "no_eligible_shots",
        "model_budget_exhausted",
    ]
    selected_shot_ids: Tuple[str, ...]
    skipped_short_shot_ids: Tuple[str, ...]
    newly_described_ready: int
    model_dispatches: int
    manifest_path: Optional[Path] = None
    error: Optional[str] = None


def create_pilot_catalog_backup(
    catalog_path: Union[Path, str],
    *,
    backup_path: Optional[Union[Path, str]] = None,
) -> Path:
    """Copy a SQLite catalog via sqlite3.Connection.backup beside shared assets/.

    Keeping the backup in the same parent directory preserves relative ``assets/<sha256>.jpg``
    paths while keeping the original SQLite database unmodified during pilot runs.
    """
    import sqlite3

    raw_source = Path(catalog_path)
    if raw_source.is_symlink() or not raw_source.is_file():
        raise ValueError("Source catalog must be an existing regular SQLite file")
    if raw_source.suffix.lower() not in (".sqlite", ".sqlite3", ".db"):
        raise ValueError("Source catalog must use a .sqlite, .sqlite3 or .db extension")
    source = raw_source.resolve()

    if backup_path is None:
        dest = source.with_name(f"{source.stem}.pilot{source.suffix}")
    else:
        raw_dest = Path(backup_path)
        if raw_dest.is_symlink():
            raise ValueError("Pilot backup catalog path must not be a symlink")
        if raw_dest.exists() and raw_dest.is_dir():
            raise ValueError("Pilot backup catalog path must not be a directory")
        dest = raw_dest.resolve()
        if dest.parent != source.parent:
            raise ValueError(
                "Pilot backup must stay in the source catalog directory so relative assets remain valid"
            )
    if dest == source:
        raise ValueError("Pilot backup path must differ from the source catalog path")
    if dest.suffix.lower() not in (".sqlite", ".sqlite3", ".db"):
        raise ValueError("Pilot backup catalog must use a .sqlite, .sqlite3 or .db extension")

    tmp_dest = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp_dest.unlink(missing_ok=True)
    try:
        with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as src_conn:
            with closing(sqlite3.connect(str(tmp_dest))) as dst_conn:
                src_conn.backup(dst_conn)
        os.replace(tmp_dest, dest)
    finally:
        tmp_dest.unlink(missing_ok=True)
    return dest


def filter_short_shots(
    shots: Sequence[ManifestShot],
    *,
    min_hold: float = DEFAULT_MIN_HOLD_SECONDS,
) -> Tuple[List[ManifestShot], Tuple[str, ...]]:
    """Filter out shots shorter than min_hold from preparation without mutating SQLite."""
    if type(min_hold) not in (int, float) or not math.isfinite(min_hold) or min_hold < 0:
        raise ValueError("min_hold must be a finite nonnegative number")
    eligible: List[ManifestShot] = []
    skipped: List[str] = []
    for shot in shots:
        if (shot.source_end - shot.source_start) < float(min_hold):
            skipped.append(shot.shot_id)
        else:
            eligible.append(shot)
    return eligible, tuple(skipped)


def _gap_order_indices(count: int) -> List[int]:
    """Order ``0..count-1`` deterministically by halving midpoint intervals."""
    if count <= 0:
        return []
    if count == 1:
        return [0]
    order: List[int] = [0, count - 1]
    seen: Set[int] = {0, count - 1}
    queue: deque[Tuple[int, int]] = deque([(0, count - 1)])
    while queue:
        lo, hi = queue.popleft()
        if hi - lo <= 1:
            continue
        mid = (lo + hi) // 2
        if mid not in seen:
            seen.add(mid)
            order.append(mid)
        queue.append((lo, mid))
        queue.append((mid, hi))
    return order


def select_adaptive_description_batch(
    manifest: BlockManifest,
    shots: Sequence[ManifestShot],
    ready_shot_ids: Set[str],
    active_block_ids: Sequence[str],
    *,
    min_hold: float = DEFAULT_MIN_HOLD_SECONDS,
    batch_size: int = DEFAULT_PREPARATION_BATCH_SHOTS,
    max_requests: Optional[int] = None,
    shot_batch_size: int = DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE,
) -> Tuple[str, ...]:
    """Pick up to batch_size undescribed shots >= min_hold across under-described active blocks.

    Within each active block, candidates are ordered in deterministic midpoint gap order so
    sparse batches sample broadly across time instead of clustering at the start of a block.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(shot_batch_size) is not int or shot_batch_size < 1:
        raise ValueError("shot_batch_size must be a positive integer")
    if max_requests is not None and (type(max_requests) is not int or max_requests < 0):
        raise ValueError("max_requests must be a nonnegative integer when supplied")
    if not active_block_ids:
        return ()

    effective_limit = batch_size
    if max_requests is not None:
        effective_limit = min(effective_limit, max_requests * shot_batch_size)
    if effective_limit <= 0:
        return ()

    # Validate block IDs via resolve_scope_records before inspecting per-block coverage.
    resolve_scope_records(manifest, active_block_ids, include_overlapping=True)

    shots_by_id = {shot.shot_id: shot for shot in shots}
    blocks_by_id = {block.block_id: block for block in manifest.blocks}

    per_block: List[Dict[str, Any]] = []
    for block_id in active_block_ids:
        block = blocks_by_id[block_id]
        block_shots = [shots_by_id[sid] for sid in block.overlapping_shot_ids if sid in shots_by_id]
        eligible, _ = filter_short_shots(block_shots, min_hold=min_hold)
        if not eligible:
            continue
        ready_count = sum(1 for shot in eligible if shot.shot_id in ready_shot_ids)
        undescribed = [shot for shot in eligible if shot.shot_id not in ready_shot_ids]
        gap_ordered = [undescribed[idx].shot_id for idx in _gap_order_indices(len(undescribed))]
        if gap_ordered:
            per_block.append(
                {
                    "block_id": block_id,
                    "block_index": block.block_index,
                    "eligible_count": len(eligible),
                    "covered_count": ready_count,
                    "queue": deque(gap_ordered),
                }
            )

    selected: List[str] = []
    selected_set: Set[str] = set()
    while len(selected) < effective_limit and per_block:
        available = [item for item in per_block if item["queue"]]
        if not available:
            break
        # Pick the currently least-covered active block so waves balance across selected blocks.
        best = min(
            available,
            key=lambda item: (item["covered_count"] / item["eligible_count"], item["block_index"]),
        )
        picked: Optional[str] = None
        while best["queue"]:
            candidate_id = best["queue"].popleft()
            if candidate_id not in selected_set:
                picked = candidate_id
                break
        if picked is None:
            continue
        selected_set.add(picked)
        selected.append(picked)
        best["covered_count"] += 1

    return tuple(selected)


def freeze_selection_manifest(
    manifest_path: Union[Path, str],
    *,
    source_id: str,
    analysis_id: str,
    block_manifest_id: str,
    revision_id: str,
    wave_index: int,
    scope_id: str,
    min_hold: float,
    selected_shot_ids: Sequence[str],
    skipped_short_shot_ids: Sequence[str],
) -> Dict[str, Any]:
    """Write or validate an immutable wave selection manifest prior to dispatching VLM calls."""
    path = Path(manifest_path)
    if path.is_symlink():
        raise ValueError("Selection manifest path must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    expected_identity = {
        "version": SELECTION_MANIFEST_VERSION,
        "source_id": source_id,
        "analysis_id": analysis_id,
        "block_manifest_id": block_manifest_id,
        "revision_id": revision_id,
        "wave_index": wave_index,
        "scope_id": scope_id,
        "min_hold": float(min_hold),
    }
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved_identity = {key: saved.get(key) for key in expected_identity}
        if saved_identity != expected_identity:
            raise ValueError("Frozen wave selection manifest identity changed; use a new output")
        return saved

    payload = {
        **expected_identity,
        "selected_shot_ids": list(selected_shot_ids),
        "skipped_short_shot_ids": list(skipped_short_shot_ids),
    }
    write_json_atomic(path, payload, ensure_ascii=False, overwrite=False)
    return payload


def prepare_scoped_description_wave(
    *,
    video_path: Path,
    catalog_path: Path,
    manifest: BlockManifest,
    shots: Sequence[ManifestShot],
    ready_shot_ids: Set[str],
    active_block_ids: Sequence[str],
    scope_id: str,
    revision_id: str,
    wave_index: int,
    manifest_path: Path,
    review_path: Path,
    provider: Any,
    ledger: RunRequestLedger,
    min_hold: float = DEFAULT_MIN_HOLD_SECONDS,
    batch_size: int = DEFAULT_PREPARATION_BATCH_SHOTS,
    shot_batch_size: int = DEFAULT_DESCRIPTION_SHOT_BATCH_SIZE,
    description_workers: int = 1,
    min_remaining_after: int = 3,
    check_cancelled: Optional[Callable[[], None]] = None,
) -> ScopedDescriptionWaveResult:
    """Select, freeze and describe one bounded wave of undescribed shots under the run ledger."""
    from clipflow.application.sources.descriptions import describe_source

    if check_cancelled is not None:
        check_cancelled()

    manifest_file = Path(manifest_path)
    if manifest_file.is_symlink():
        raise ValueError("Wave manifest path must not be a symlink")

    scoped_ids, _ = resolve_scope_records(manifest, active_block_ids, include_overlapping=True)
    scoped_set = set(scoped_ids)
    scoped_shots = [shot for shot in shots if shot.shot_id in scoped_set]
    _, skipped_short = filter_short_shots(scoped_shots, min_hold=min_hold)

    if manifest_file.exists():
        saved = freeze_selection_manifest(
            manifest_file,
            source_id=manifest.source_id,
            analysis_id=manifest.analysis_id,
            block_manifest_id=manifest.manifest_id,
            revision_id=revision_id,
            wave_index=wave_index,
            scope_id=scope_id,
            min_hold=min_hold,
            selected_shot_ids=(),
            skipped_short_shot_ids=skipped_short,
        )
        frozen_ids = tuple(saved["selected_shot_ids"])
        pending_ids = tuple(sid for sid in frozen_ids if sid not in ready_shot_ids)
        if not pending_ids:
            return ScopedDescriptionWaveResult(
                status="reused_manifest",
                selected_shot_ids=frozen_ids,
                skipped_short_shot_ids=tuple(saved.get("skipped_short_shot_ids", skipped_short)),
                newly_described_ready=0,
                model_dispatches=0,
                manifest_path=manifest_file,
            )
    else:
        available_requests = max(0, ledger.remaining_requests() - min_remaining_after)
        all_candidates = select_adaptive_description_batch(
            manifest,
            shots,
            ready_shot_ids,
            active_block_ids,
            min_hold=min_hold,
            batch_size=batch_size,
            max_requests=None,
            shot_batch_size=shot_batch_size,
        )
        if not all_candidates:
            return ScopedDescriptionWaveResult(
                status="no_eligible_shots",
                selected_shot_ids=(),
                skipped_short_shot_ids=skipped_short,
                newly_described_ready=0,
                model_dispatches=0,
            )
        if available_requests <= 0:
            try:
                ledger.require_wave_budget(1, min_remaining_after=min_remaining_after)
            except ModelBudgetExhaustedError as error:
                return ScopedDescriptionWaveResult(
                    status="model_budget_exhausted",
                    selected_shot_ids=(),
                    skipped_short_shot_ids=skipped_short,
                    newly_described_ready=0,
                    model_dispatches=0,
                    error=str(error),
                )
        frozen_ids = all_candidates[: available_requests * shot_batch_size]
        needed_requests = math.ceil(len(frozen_ids) / shot_batch_size)
        try:
            ledger.require_wave_budget(needed_requests, min_remaining_after=min_remaining_after)
        except ModelBudgetExhaustedError as error:
            return ScopedDescriptionWaveResult(
                status="model_budget_exhausted",
                selected_shot_ids=(),
                skipped_short_shot_ids=skipped_short,
                newly_described_ready=0,
                model_dispatches=0,
                error=str(error),
            )
        freeze_selection_manifest(
            manifest_file,
            source_id=manifest.source_id,
            analysis_id=manifest.analysis_id,
            block_manifest_id=manifest.manifest_id,
            revision_id=revision_id,
            wave_index=wave_index,
            scope_id=scope_id,
            min_hold=min_hold,
            selected_shot_ids=frozen_ids,
            skipped_short_shot_ids=skipped_short,
        )

    before_dispatches = ledger.total_dispatches
    wrapped = ledger.provider_for(
        provider,
        stage="source_description",
        revision_id=revision_id,
        check_cancelled=check_cancelled,
    )
    try:
        result = describe_source(
            video_path,
            catalog_path,
            wrapped,
            selected_shot_ids=frozen_ids,
            batch_size=shot_batch_size,
            review_path=review_path,
            reuse_ready=True,
            workers=description_workers,
        )
    except ModelBudgetExhaustedError as error:
        return ScopedDescriptionWaveResult(
            status="model_budget_exhausted",
            selected_shot_ids=frozen_ids,
            skipped_short_shot_ids=skipped_short,
            newly_described_ready=0,
            model_dispatches=ledger.total_dispatches - before_dispatches,
            manifest_path=manifest_file,
            error=str(error),
        )

    return ScopedDescriptionWaveResult(
        status="described",
        selected_shot_ids=frozen_ids,
        skipped_short_shot_ids=skipped_short,
        newly_described_ready=int(result.get("ready", 0)),
        model_dispatches=ledger.total_dispatches - before_dispatches,
        manifest_path=manifest_file,
    )
