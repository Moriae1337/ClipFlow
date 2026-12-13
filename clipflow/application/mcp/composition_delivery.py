"""Preflight editable timeline writers separately from flattened renders."""

from __future__ import annotations

import json
import subprocess
import sys
from uuid import uuid4

from clipflow.animation.composition_export import fusion, issues, jsx, otio, placement_transform
from clipflow.application.mcp.animation_capcut import builder_path
from clipflow.application.mcp.overlay_layers import resolve_files, snapshot
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.rendering.animation_video import has_audio

_BUILD = """
import json,sys
sys.path.insert(0,sys.argv[1])
from apply_materials import apply_video
from manage_materials import update_placement
params=json.load(sys.stdin)
draft=params["draft"]
warnings=[]
for row in params["rows"]:
    layout=row.pop("layout")
    result=apply_video(draft,**row)
    warnings.extend(result["warnings"])
    if not result["check_result"]["valid"]:
        raise ValueError("Invalid segment")
    if layout:
        result=update_placement(result["draft"],result["added_segment_ids"][0],layout=layout)
        warnings.extend(result["warnings"])
        if not result["check_result"]["valid"]:
            raise ValueError("Invalid opacity")
    draft=result["draft"]
json.dump([draft,warnings],sys.stdout,allow_nan=False)
"""


def _capcut(plan, uris):
    """Apply supplied media references through the installed local STDraft builder."""
    rows = []
    for index, layer in enumerate(plan.layers):
        first = round(layer.start_frame * 1000 / plan.fps)
        end = round((layer.start_frame + layer.duration_frames) * 1000 / plan.fps)
        layout = {"alpha": layer.opacity.value} if layer.opacity.value != 1 else {}
        transform = placement_transform(layer)
        if transform:
            layout.update(
                position_x=2 * transform.offset_x,
                position_y=-2 * transform.offset_y,
                scale_x=transform.scale,
                scale_y=transform.scale,
                rotation=transform.rotation_deg,
            )
        rows.append(
            dict(
                source=uris[layer.id],
                start_ms=first,
                duration_ms=end - first,
                meta_type="photo" if layer.source_id.lower().endswith(".png") else "video",
                source_start_ms=round(layer.source_start_seconds * 1000),
                volume=0 if index else 1,
                layer=index,
                layout=layout,
            )
        )
    header = {
        "version": "0.1.0",
        "segments": [
            {
                "id": "draft",
                "type": "DRAFT",
                "attributes": {"width": plan.width, "height": plan.height, "ratio_type": "custom"},
            }
        ],
    }
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", _BUILD, str(builder_path())],
        input=json.dumps(dict(draft=header, rows=rows)),
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=60,
    )
    if result.returncode:
        raise ValueError("CapCut validation failed: " + result.stderr[-400:])
    return json.loads(result.stdout)


def export(ws, composition, target, write, allow_approximation, uris):
    """Keep the pinned recipe beside every script or timeline and never auto-bake."""
    plan = snapshot(ws, composition)
    files = resolve_files(ws, plan)
    errors = issues(plan, target)
    warnings = {
        "otio": [
            "Placement interchange. Effects, masks, retiming and adjustments survive as metadata only.",
            "Media fit, still duration and audio conform depend on the importer.",
        ],
        "after_effects": [
            "Opacity and centered transparent transform curves are sampled once per frame. Verify fit, compositing space and audio."
        ],
        "fusion": [
            "Prepare named inputs fitted and trimmed on the timeline. Review before connecting MediaOut.",
            "Audio stays on the Resolve timeline.",
        ],
        "capcut": [
            "Provide existing CapCut media URIs by layer ID. No upload is performed.",
            "Rounded to milliseconds. Check fitting, available duration and audio in the editor.",
        ],
    }[target]
    inputs = [
        {
            "layer": layer.id,
            "source": layer.source_id,
            "start": layer.start_frame,
            "duration": layer.duration_frames,
            "source_start_seconds": layer.source_start_seconds,
            "binding": f"CF_Input_{i}" if target == "fusion" else layer.id,
        }
        for i, layer in enumerate(plan.layers)
    ]
    missing = [i["layer"] for i in inputs if target == "capcut" and not uris.get(i["layer"])]
    report = dict(
        target=target,
        unsupported=errors,
        warnings=warnings,
        inputs=inputs,
        missing=missing,
        fps=str(plan.fps),
        width=plan.width,
        height=plan.height,
        frames=plan.duration_frames,
        baked=False,
        native_verified=False,
    )
    if errors and target != "otio":
        return dict(report, status="unsupported")
    if missing:
        return dict(report, status="missing_media_uris")
    if not write or not allow_approximation:
        return dict(report, status="preflight" if not write else "approximation_required")
    if target == "otio":
        name = "layers.otio"
        content = otio(plan, files, has_audio(files["base"]))
    elif target == "after_effects":
        name = "layers.jsx"
        content = jsx(plan, files)
    elif target == "fusion":
        name = "layers.lua"
        content = fusion(plan)
    else:
        name = "layers.stdraft.json"
        content, notices = _capcut(plan, uris)
        warnings.extend(notices)
    directory = ws.create_run("export_" + uuid4().hex)
    path = directory / name
    if isinstance(content, dict):
        write_json_atomic(path, content, overwrite=False)
    else:
        path.write_text(content, encoding="utf8")
    recipe = directory / "pinned.composition.json"
    write_json_atomic(recipe, plan.model_dump(mode="json"), overwrite=False)
    return dict(
        report,
        status="written",
        path=path.relative_to(ws.root).as_posix(),
        composition=recipe.relative_to(ws.root).as_posix(),
        original=composition,
    )
