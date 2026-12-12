"""Human-readable reviews for planned clips and candidate scene descriptions."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Optional

from clipflow.contracts.inference import StructuredModel
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.plan import EditPlan
from clipflow.infrastructure.cache import VideoAnalysisCache
from clipflow.scenes.adapters.cards import (
    create_description_cards,
    create_scene_cards,
    sample_trim_times,
)
from clipflow.scenes.settings import (
    DESCRIPTION_FRAME_LIMIT,
    FRAME_LIMIT_ERROR,
    valid_frame_limit,
)
from clipflow.scenes.vlm import DESCRIPTION_PROMPT, SceneDescriber


def _original_candidates(
    edit_plan: EditPlan, video_cache: VideoAnalysisCache
) -> list[Optional[CandidateSegment]]:
    """Match each planned trim to a cached source candidate without reanalysis.

    :param edit_plan: Plan containing trimmed clips.
    :param video_cache: Cache storing original candidate segments.
    :returns: Aligned original candidate segment for each clip, or None if unmatched.
    """
    by_source = {}
    for clip in edit_plan.clips:
        if clip.asset_path not in by_source:
            by_source[clip.asset_path] = (
                video_cache.peek_candidates_for(Path(clip.asset_path), asset_id="inspection") or []
            )

    originals = []
    for clip in edit_plan.clips:
        matches = [
            candidate
            for candidate in by_source[clip.asset_path]
            if candidate.source_start <= clip.source_start + 1e-3
            and clip.source_end <= candidate.source_end + 1e-3
        ]
        originals.append(min(matches, key=lambda candidate: candidate.duration) if matches else None)
    return originals


def export_selected_clip_review(
    edit_plan: EditPlan, directory: Path, video_cache: VideoAnalysisCache
) -> Path:
    """Export scene-card comparisons and a source-trim manifest.

    :param edit_plan: Validated edit plan with video clips.
    :param directory: Destination directory for review assets.
    :param video_cache: Analysis cache for original scenes.
    :returns: HTML index path; manifest timeline seconds are relative to music start.
    :raises ValueError: If the plan is empty or its scene cards cannot be created.
    """
    if not edit_plan.clips:
        raise ValueError("The edit plan has no video clips to inspect.")

    directory.mkdir(parents=True, exist_ok=True)
    trimmed_candidates = [
        CandidateSegment(
            asset_id=f"clip_{index:04d}",
            file_path=clip.asset_path,
            source_start=clip.source_start,
            source_end=clip.source_end,
        )
        for index, clip in enumerate(edit_plan.clips, start=1)
    ]
    trimmed_cards = create_scene_cards(
        trimmed_candidates,
        labels=("START", "MID", "END"),
        sample_times=sample_trim_times,
    )
    originals = _original_candidates(edit_plan, video_cache)
    original_cards = iter(create_scene_cards([candidate for candidate in originals if candidate is not None]))

    manifest = []
    sections = []
    for index, (clip, card, original) in enumerate(zip(edit_plan.clips, trimmed_cards, originals), start=1):
        image_name = f"clip_{index:04d}.jpg"
        (directory / image_name).write_bytes(card.image_bytes)
        original_image = None
        if original is not None:
            original_image = f"clip_{index:04d}_original.jpg"
            (directory / original_image).write_bytes(next(original_cards).image_bytes)
        timeline_start = clip.timeline_start - edit_plan.music_start
        timeline_end = clip.timeline_end - edit_plan.music_start
        manifest.append(
            {
                "clip_index": index,
                "trimmed_image": image_name,
                "original_image": original_image,
                "asset_path": clip.asset_path,
                "source_start": clip.source_start,
                "source_end": clip.source_end,
                "candidate_start": original.source_start if original else None,
                "candidate_end": original.source_end if original else None,
                "timeline_start": timeline_start,
                "timeline_end": timeline_end,
            }
        )
        original_html = (
            f"<div><h3>Scene offered to LLM · {original.source_start:.2f}–{original.source_end:.2f}s</h3>"
            f'<a href="{original_image}"><img src="{original_image}" '
            f'alt="Original scene card for clip {index}"></a></div>'
            if original is not None
            else "<div><h3>Scene offered to LLM</h3><p>Unavailable: candidate analysis cache is missing or changed.</p></div>"
        )
        sections.append(
            f"<section><h2>Clip {index:02d} · {timeline_start:.2f}–{timeline_end:.2f}s on timeline</h2>"
            f'<p>{html.escape(Path(clip.asset_path).name)}</p><div class="comparison">'
            f"{original_html}<div><h3>Actual trim · {clip.source_start:.2f}–{clip.source_end:.2f}s</h3>"
            f'<a href="{image_name}"><img src="{image_name}" '
            f'alt="First, middle, and last frames of clip {index}"></a></div></div></section>'
        )

    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    index_path = directory / "index.html"
    index_path.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>ClipFlow selected clips</title><style>"
        "body{font:16px system-ui;background:#15171b;color:#eee;max-width:1600px;margin:32px auto;padding:0 16px}"
        "section{background:#22252b;border-radius:12px;padding:12px 18px;margin:18px 0}"
        "h1{font-size:24px}h2{font-size:18px;margin:0}h3{font-size:15px;margin:12px 0 8px}"
        "p{color:#bbb;margin:8px 0}.comparison{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}"
        "img{display:block;width:100%;height:auto}@media(max-width:800px){.comparison{grid-template-columns:1fr}}"
        "</style></head><body>"
        f"<h1>Selected clips · {len(manifest)} shots</h1>"
        "<p>Left: the full candidate scene shown to the LLM. Right: the first, middle, and last frames "
        "inside the selected trim. Click a card to inspect it at full size.</p>"
        + "".join(sections)
        + "</body></html>",
        encoding="utf-8",
    )
    return index_path


def export_scene_description_review(
    video_path: Path,
    output_dir: Path,
    video_cache: VideoAnalysisCache,
    provider: Optional[StructuredModel] = None,
    limit: int = 6,
    sampling: str = "2fps",
    max_frames: int = DESCRIPTION_FRAME_LIMIT,
    refresh_descriptions: bool = False,
) -> Path:
    """Sample candidates over the source; optionally describe them via the API.

    :param video_path: Source video path.
    :param output_dir: Directory for generated review assets.
    :param video_cache: Analysis cache for candidate retrieval.
    :param provider: Optional inference model provider.
    :param limit: Number of candidates to sample (1 to 30).
    :param sampling: Sampling method ("three" or "2fps").
    :param max_frames: Maximum frames for 2fps sampling (3 to 24).
    :param refresh_descriptions: Ignore cached descriptions if True.
    :returns: Path to generated index.html.
    :raises ValueError: If parameters are outside allowed bounds.
    :raises FileNotFoundError: If video file does not exist.
    """
    if not 1 <= limit <= 30:
        raise ValueError("Scene limit must be between 1 and 30.")
    if sampling not in {"three", "2fps"}:
        raise ValueError("Sampling must be 'three' or '2fps'.")
    if not valid_frame_limit(max_frames):
        raise ValueError(FRAME_LIMIT_ERROR + ".")
    source = video_path.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source video not found: {source}")
    candidates = video_cache.candidates_for(source, "video_01")
    if not candidates:
        raise ValueError("No eligible scenes found in the source video.")
    count = min(limit, len(candidates))
    indices = (
        [len(candidates) // 2]
        if count == 1
        else [round(i * (len(candidates) - 1) / (count - 1)) for i in range(count)]
    )
    selected = [candidates[i] for i in indices]
    sample_times = None
    if sampling == "three":
        cards = video_cache.cards_for(selected)
    else:
        cards, sample_times = create_description_cards(selected, max_frames=max_frames)
    output_dir.mkdir(parents=True, exist_ok=True)
    for card in cards:
        (output_dir / f"scene_{card.candidate_index:04d}.jpg").write_bytes(card.image_bytes)
    manifest = [
        {
            "scene_id": i,
            "candidate_index": original,
            "source_start": candidate.source_start,
            "source_end": candidate.source_end,
            "sample_times": sample_times[i] if sample_times is not None else None,
            "sampling": sampling,
            "image": f"scene_{i:04d}.jpg",
        }
        for i, (original, candidate) in enumerate(zip(indices, selected))
    ]
    (output_dir / "inputs.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "scenes": manifest,
                "prompt": DESCRIPTION_PROMPT,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    descriptions = (
        SceneDescriber(provider, cache=video_cache, refresh=refresh_descriptions).describe(
            selected, cards, sample_times
        )
        if provider
        else []
    )
    scene_rows: list[dict[str, Any]] = [
        {**row, "description": description.model_dump() if description else None}
        for row, description in zip(manifest, descriptions or [None] * count)  # type: ignore[list-item]
    ]
    payload: dict[str, Any] = {
        "status": "described" if provider else "prepared_only",
        "provider": provider.name if provider else None,
        "model": provider.model if provider else None,
        "sampling": sampling,
        "max_frames": max_frames if sampling == "2fps" else 3,
        "evidence": "Sampled still images per candidate; not continuous video.",
        "scenes": scene_rows,
    }
    (output_dir / "descriptions.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sections = []
    for row in scene_rows:
        description = row["description"]
        text = (
            "<dl>"
            + "".join(
                f"<dt>{html.escape(key)}</dt><dd>{html.escape(str(value))}</dd>"
                for key, value in description.items()
                if key != "scene_id"
            )
            + "</dl>"
            if description
            else "<p>Scene card prepared. No API request was made.</p>"
        )
        sections.append(
            f"<section><h2>Candidate {row['candidate_index']}: "
            f"{row['source_start']:.3f}–{row['source_end']:.3f} s</h2>"
            f"<p>Sampling: {row['sampling']}; "
            f"frames: {len(row['sample_times']) if row['sample_times'] is not None else 3}</p>"
            f'<img src="{row["image"]}" alt="Sampled scene frames">{text}</section>'
        )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>Scene description review</title><style>body{font:16px system-ui;"
        "background:#191b20;color:#eee;max-width:1000px;margin:32px auto;padding:24px}"
        "img{width:100%}section{margin:32px 0}dt{font-weight:bold}dd{margin-bottom:12px}</style>"
        "<h1>Experiment: candidate descriptions</h1>"
        "<p>Descriptions use sampled frames. Verify action and completion in the video.</p>"
        + "".join(sections)
        + "</html>"
    )
    index = output_dir / "index.html"
    index.write_text(page, encoding="utf-8")
    return index.resolve()
