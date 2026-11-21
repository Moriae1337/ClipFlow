"""Make one whole-song edit: block map, chapter outline, every chapter, join and render."""

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

from clipflow.infrastructure.json_io import write_json_atomic

KEPT_STATUSES = ("planned", "draft_needs_review")


def find_block_map(candidates: Iterable[Path], source_id: str, analysis_id: str) -> Optional[Path]:
    """Return the newest complete block map of this exact source analysis, if any.

    Block summaries are cached under the provider's model name, which differs per connected job;
    reusing a finished map avoids paying for every block again.
    """
    best = None
    for path in candidates:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        blocks = data.get("blocks") if isinstance(data, dict) else None
        if (
            isinstance(blocks, list)
            and blocks
            and data.get("source_id") == source_id
            and data.get("analysis_id") == analysis_id
            and len(blocks) == data.get("blocks_total")
            and (best is None or Path(path).stat().st_mtime > best.stat().st_mtime)
        ):
            best = Path(path)
    return best


def make_song_edit(
    video: Path,
    audio: Path,
    output_dir: Path,
    *,
    catalog_path: Path,
    brief: str,
    provider: Any,
    block_maps: Iterable[Path] = (),
    max_model_dispatches: int = 300,
    scene_workers: int = 4,
    description_workers: int = 4,
    progress: Callable[[float, str], None] = lambda percent, message: None,
) -> Dict[str, Any]:
    """Plan and render the whole song as consecutive chapters with one connected provider.

    :param block_maps: Existing ``block_map.json`` files that may be reused for this source.
    :param max_model_dispatches: Per-chapter cap; the provider's own lifetime limit bounds the whole song.
    :returns: Joined plan path, rendered preview, outline, per-chapter results and draft review entries.
    :raises ValueError: An unindexable source, an outline without chapters, or a chapter that stopped;
        finished chapters stay in ``output_dir`` for inspection.
    """
    from clipflow.application.editing.block_map import map_source_blocks
    from clipflow.application.editing.join import join_edit_plans
    from clipflow.application.editing.map_outline import outline_map
    from clipflow.application.generate import generate_edit
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.application.sources.indexing import index_source
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.contracts.plan import EditPlan
    from clipflow.rendering import render_preview

    output = Path(output_dir)
    progress(2, "Indexing source")
    source_id = fingerprint_source(video)
    snapshot = None
    if Path(catalog_path).is_file():
        with SourceCatalog(catalog_path) as catalog:
            snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
    if snapshot is None:
        index_source(video, catalog_path)
        with SourceCatalog(catalog_path) as catalog:
            snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
    block_map = find_block_map(block_maps, source_id, snapshot["analysis_id"])
    if block_map is None:
        progress(5, "Mapping source blocks")
        block_map = output / "block_map.json"
        map_source_blocks(
            video, catalog_path, provider=provider, output_path=block_map, workers=description_workers
        )
    progress(10, "Planning chapters over the song")
    planned = outline_map(block_map, audio, catalog_path, brief, provider=provider, output_dir=output)
    outline = json.loads(Path(planned["output"]).read_text(encoding="utf-8"))
    if not outline["chapters"]:
        raise ValueError(f"Chapter outline is {outline['status']}: no chapters to edit")
    chapters, plans, review = [], [], []
    count = len(outline["chapters"])
    for chapter in outline["chapters"]:
        i = chapter["index"]
        progress(10 + 80 * i / count, f"Chapter {i + 1}/{count}: {chapter['title']}")
        result = generate_edit(
            video,
            audio,
            output / f"chapter-{i}.mp4",
            provider=provider,
            catalog_path=catalog_path,
            theme=chapter["purpose"],
            duration=chapter["duration"],
            music_start=chapter["music_start"],
            block_selection_path=output / chapter["selection"],
            max_model_dispatches=max_model_dispatches,
            scene_workers=scene_workers,
            description_workers=description_workers,
        )
        chapters.append(dict(index=i, title=chapter["title"], status=result["status"],
                             plan=result.get("plan"), review=len(result.get("review", []))))
        if result["status"] not in KEPT_STATUSES:
            raise ValueError(
                f"Chapter {i + 1}/{count} stopped: {result['status']}; finished chapters are kept in {output}"
            )
        plans.append(EditPlan.model_validate_json(Path(result["plan"]).read_text(encoding="utf-8")))
        review += [dict(entry, chapter_index=i) for entry in result.get("review", [])]
    progress(92, "Joining chapters")
    joined = join_edit_plans(plans) if len(plans) > 1 else plans[0]
    plan_path = output / "song.edit_plan.json"
    write_json_atomic(plan_path, joined.model_dump(mode="json"), ensure_ascii=False)
    progress(95, "Rendering the whole song")
    preview = Path(render_preview(joined, str(output / "song.mp4")))
    report = dict(
        status="draft_needs_review" if review else "completed",
        plan=str(plan_path),
        preview=str(preview),
        map_outline=planned["output"],
        block_map=str(block_map),
        chapters=chapters,
        review=review,
    )
    write_json_atomic(output / "song.result.json", report, ensure_ascii=False)
    return dict(report, edit_plan=joined)
