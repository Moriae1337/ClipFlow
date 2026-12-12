import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from clipflow.animation.model import Animation
from clipflow.application.mcp.animation import save_animation
from clipflow.application.mcp.animation_capcut import build_draft, builder_path
from clipflow.application.mcp.workspace import Workspace


@pytest.fixture
def registered(tmp_path):
    (tmp_path / "clip.mp4").touch()
    workspace = Workspace(tmp_path)
    plan = Animation(video="clip.mp4", source_start=3, frames=30, effects=[
        {"id": "fade", "kind": "opacity", "params": {"value": {"keys": [
            {"at": 0, "value": .2}, {"at": .5, "value": 1}, {"at": 1, "value": .2}]}}}])
    return workspace, save_animation(workspace, plan)["path"]


def test_capcut_preflight(registered):
    ws, plan = registered
    assert build_draft(ws, plan, "n/a.json", "clip", False)["status"] == "approximation_required"
    target = {"id": "clip", "type": "VIDEO", "attributes": {"start.ms": 3000},
              "timeline": {"start.ms": 2000, "duration.ms": 1000}, "layout": {"layer": 0}}
    for field, update, reason in [("layout", {"alpha.keyframes": [{"time.ms": 0, "value": 1}]}, "conflict"),
                                  ("timeline", {"duration.ms": 2000}, "duration"),
                                  ("attributes", {"start.ms": 2000}, "trim"),
                                  ("layout", {"alpha": .8}, "Non-default")]:
        changed = deepcopy(target)
        changed[field].update(update)
        (ws.root / "edit.json").write_text(json.dumps({"segments": [changed]}))
        with pytest.raises(ValueError, match=reason):
            build_draft(ws, plan, "edit.json", "clip", True)


def test_installed_draft_builder(registered):
    try:
        path = builder_path()
    except ValueError:
        pytest.skip("Requires the optional CapCut STDraft builder")
    ws, plan = registered
    fixture = """
import sys,json
sys.path.insert(0,sys.argv[1])
from apply_materials import apply_video,apply_text
draft={"version":"0.1.0","segments":[{"id":"draft","type":"DRAFT",
       "attributes":{"width":720,"height":1280,"ratio_type":"custom"}}]}
video=apply_video(draft,source="vid://synthetic-test",start_ms=2000,duration_ms=1000,source_start_ms=3000)
title=apply_text(video["draft"],content="Test",start_ms=2000,duration_ms=1000)
print(json.dumps([video["added_segment_ids"][0],title["draft"]]))
"""
    segment_id, data = json.loads(subprocess.check_output([sys.executable, "-I", "-B", "-c", fixture, str(path)]))
    draft = ws.root / "edit.json"
    draft.write_text(json.dumps(data))
    old = draft.read_bytes()
    result = build_draft(ws, plan, "edit.json", segment_id, True)
    assert draft.read_bytes() == old
    output = json.loads(Path(result["draft"]).read_bytes())
    video = next(s for s in output["segments"] if s["id"] == segment_id)
    keys = video["layout"].pop("alpha.keyframes")
    assert [k["value"] for k in keys] == [.2, 1, .2]
    assert [k["time.ms"] for k in keys] == [0, 500, 1000]
    assert output == data

    pulse = Animation(video="clip.mp4", source_start=3, frames=30, effects=[
        {"id": "dip", "kind": "opacity", "start": 8, "end": 9, "params": {"value": .25}},
        {"id": "pan", "kind": "transform", "start": 4, "end": 16, "params": {"offset_y": .125}},
    ])
    changed = build_draft(ws, save_animation(ws, pulse)["path"], "edit.json", segment_id, True)
    assert draft.read_bytes() == old
    amended = json.loads(Path(changed["draft"]).read_bytes())
    target = next(s for s in amended["segments"] if s["id"] == segment_id)
    assert any(k["value"] == .25 for k in target["layout"]["alpha.keyframes"])
    assert any(k["value"] == -.25 for k in target["layout"]["position_y.keyframes"])
    assert target["attributes"] == video["attributes"]
    assert target["timeline"] == video["timeline"]


def test_overlay_preserves_implicit_durations(registered):
    try:
        path = builder_path()
    except ValueError:
        pytest.skip("Requires the optional CapCut STDraft builder")
    ws, plan = registered
    fixture = """
import sys,json
sys.path.insert(0,sys.argv[1])
from apply_materials import apply_video
draft={"version":"0.1.0","segments":[{"id":"draft","type":"DRAFT",
       "attributes":{"width":960,"height":540,"ratio_type":"custom"}}]}
for layer in range(2):
    video=apply_video(draft,source=f"vid://synthetic-{layer}",start_ms=0,duration_ms=1000,
                      source_start_ms=3000,layer=layer)
    draft=video["draft"]
print(json.dumps([video["added_segment_ids"][0],draft]))
"""
    segment_id, data = json.loads(subprocess.check_output([sys.executable, "-I", "-B", "-c", fixture, str(path)]))
    draft = ws.root / "pair.json"
    draft.write_text(json.dumps(data))
    before = draft.read_bytes()
    result = build_draft(ws, plan, draft.name, segment_id, True)
    assert draft.read_bytes() == before
    output = json.loads(Path(result["draft"]).read_bytes())
    overlay = next(s for s in output["segments"] if s["id"] == segment_id)
    assert overlay["layout"]["layer"] == 1
    assert [k["value"] for k in overlay["layout"].pop("alpha.keyframes")] == [.2, 1, .2]
    assert output == data
