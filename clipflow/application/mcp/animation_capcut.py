"""Apply a placement to a new copy of a local STDraft through CapCut's builder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from clipflow.animation.edit import revision
from clipflow.animation.interchange import capcut_layout, check_samples, preflight
from clipflow.application.mcp.animation import load_animation, snapshot
from clipflow.application.mcp.workspace import Workspace


def builder_path() -> Path:
    """Use the server owner's installation, never a path from the draft."""
    configured = os.environ.get("CLIPFLOW_CAPCUT_BUILDER")
    base = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    root = (Path(configured) if configured else
            base / "plugins/cache/CapCut/CapCut/0.2.6/skills/capcut-stdraft-builder")
    scripts = root / "scripts"
    if not scripts.is_absolute() or not (scripts / "manage_materials.py").is_file():
        raise ValueError("Install the CapCut builder or export a layout patch instead.")
    return scripts


_RUN = """
import json,sys
sys.path.insert(0, sys.argv[1])
from manage_materials import update_placement
from stdraft_builder import STDraftModel
request = json.load(sys.stdin)
expected = request.pop("expected")
result = update_placement(**request)
if result["draft"] != expected:
    # Restore can materialize implicit source durations on overlapping clips.
    model = STDraftModel()
    if model.restore(expected) == 0 and model.check()["valid"] and model.dump(compact=False) == result["draft"]:
        result["draft"] = expected
json.dump(result, sys.stdout, allow_nan=False)
"""


def _place(draft: dict, segment_id: str, layout: dict, expected: dict) -> dict:
    if getattr(sys, "frozen", False):
        raise ValueError("Use a Python MCP server for the optional CapCut builder.")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", _RUN, str(builder_path())],
        input=json.dumps({"draft": draft, "segment_id": segment_id, "layout": layout,
                          "expected": expected}, allow_nan=False),
        capture_output=True, text=True, encoding="utf-8", timeout=45,
    )
    if proc.returncode:
        raise ValueError(f"CapCut placement rejected: {proc.stderr.splitlines()[-1][:400] if proc.stderr else 'error'}")
    result = json.loads(proc.stdout)
    if not result["check_result"]["valid"]:
        raise ValueError("The complete draft did not pass CapCut structural validation.")
    return result


def build_draft(workspace: Workspace, path: str, draft_path: str, segment_id: str, allow_approximation: bool) -> dict:
    """Ensure the writer preserves every field outside the selected layout."""
    plan = load_animation(workspace, path)
    check_samples(plan)
    report = preflight(plan, "capcut")
    result = {"report": report, "revision": revision(plan)}
    if not report["supported"]:
        return {**result, "status": "unsupported"}
    if not allow_approximation and any(r["mode"] == "approximate" for r in report["effects"]):
        return {**result, "status": "approximation_required"}
    source = workspace.contained(workspace.root / draft_path)
    if source.suffix.lower() != ".json" or not source.is_file() or source.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Expected a workspace .json STDraft up to 32 MiB.")
    draft = json.loads(source.read_bytes())
    if not isinstance(draft, dict) or not isinstance(draft.get("segments"), list):
        raise ValueError("Expected a complete CapCut draft.")
    expected = deepcopy(draft)
    if not all(isinstance(s, dict) for s in expected["segments"]):
        raise ValueError("Malformed STDraft segment.")
    targets = [s for s in expected["segments"] if s.get("id") == segment_id]
    if len(targets) != 1 or targets[0]["type"] not in ("VIDEO", "TEXT"):
        raise ValueError("Select one existing VIDEO or TEXT segment by id.")
    target = targets[0]
    roots = [s.get("id") for s in expected["segments"] if s.get("type") == "DRAFT"]
    if roots and (len(roots) != 1 or target.get("parent_id") != roots[0]):
        raise ValueError("Select a root-level VIDEO or TEXT segment.")
    attrs, span = target["attributes"], target["timeline"]
    duration = span.get("duration.ms")
    if duration is None:
        duration = span["end.ms"] - span["start.ms"]
    if duration != round(plan.frames * 1000 / plan.rate.fps):
        raise ValueError("The selected segment duration differs from the animation.")
    if attrs.get("start.ms", 0) != round(plan.source_start * 1000) or attrs.get("speed", 1) != 1:
        raise ValueError("Use a 1x segment matching the source trim.")
    layout = {}
    for effect in plan.effects:
        if effect.enabled:
            layout.update(capcut_layout(plan, effect)[0])
    if not layout:
        raise ValueError("No active layout controls.")
    dest = target.setdefault("layout", {})
    for k in layout:
        base = k.split(".")[0]
        if dest.get(base + ".keyframes"):
            raise ValueError(f"Existing {base} keys would conflict. Use an unanimated segment.")
        default = 1 if base in ("scale_x", "scale_y", "alpha") else 0
        if dest.get(base, default) != default:
            raise ValueError(f"Non-default {base} would be replaced. Use a neutral layout.")
    dest.update(layout)
    built = _place(draft, segment_id, layout, expected)
    if built["draft"] != expected:
        raise ValueError("CapCut changed data beyond the requested layout. No draft written.")
    run = workspace.create_run("animation_capcut_" + uuid4().hex)
    output = run / "animation.stdraft.json"
    output.write_text(json.dumps(built["draft"], ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return {**result, **snapshot(run, plan), "status": "written", "draft": str(output),
            "segment_id": segment_id, "controls": list(layout), "warnings": built["warnings"]}
