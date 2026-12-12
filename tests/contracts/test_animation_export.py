import json
import shutil
import subprocess
from pathlib import Path

import pytest

from clipflow.animation.after_effects import payload
from clipflow.animation.interchange import capcut_layout, preflight
from clipflow.animation.model import Animation
from clipflow.application.mcp.animation import check_animation, export_animation, save_animation
from clipflow.application.mcp.workspace import Workspace


def make_plan(*extras):
    return Animation(video="clip.mp4", frames=30, source_start=3, effects=[
        {"id": "fade", "kind": "opacity", "params": {"value": {"keys": [
            {"at": 0, "value": 0, "outgoing": {"value": .25, "influence": 25}},
            {"at": .5, "value": 1, "incoming": {"value": .5, "influence": 50}},
            {"at": 1, "value": 0}]}}}, *extras])


def save(tmp_path, plan):
    ws = Workspace(tmp_path)
    (tmp_path / "clip.mp4").touch()
    return ws, save_animation(ws, plan)["path"]


def test_native_tracks(tmp_path):
    plan = make_plan()
    p = payload(plan, tmp_path / "clip.mp4")
    assert p["trim"] == 3
    k = p["layers"][0]["tracks"]["value"]["points"]
    assert [a["t"] for a in k] == [0, .5, 1]
    assert k[0]["outEase"] == [2, 25]
    assert k[1]["inEase"] == [2, 50]
    ws, path = save(tmp_path, plan)
    report = check_animation(ws, path)
    assert all(r["supported"] for r in report["targets"])
    result = export_animation(ws, path, "fusion", False)
    script = Path(result["artifact"]).read_text()
    group = Path(result["zero_origin_setting"]).read_text()
    assert "CF1_fade_NumberIn1 = BezierSpline" in group
    assert "Background {" not in group and "r1*n1" in group
    assert "[15.0] = {1.0, LH = {7.5, 0.5}" in group
    assert "[first + 15.0] = {1.0, LH = {first + 7.5, 0.5}" in script
    assert "RH = {first + 3.75, 0.25}" in script
    assert "SetKeyFrames(keys, true)" in script
    assert export_animation(ws, path, "capcut", False)["status"] == "approximation_required"
    cc = export_animation(ws, path, "capcut", True)
    patch = json.loads(Path(cc["artifact"]).read_text())
    assert patch["source_start_ms"] == 3000
    assert {"time.ms": 500, "value": 1} in patch["layout"]["alpha.keyframes"]
    assert cc["report"]["effects"][0]["metrics"]["alpha"]["max_linear_error"] <= .01
    assert Path(path).read_bytes() == Path(cc["path"]).read_bytes()


@pytest.mark.parametrize("target", ["fusion", "capcut", "after_effects"])
def test_blocked_stack_has_no_partial_export(tmp_path, target):
    plan = make_plan({"id": "mask", "kind": "opacity", "mask": {"shape": "ellipse"}},
                     {"id": "light", "kind": "glow"})
    ws, path = save(tmp_path, plan)
    before = set(tmp_path.rglob("*"))
    result = export_animation(ws, path, target, True)
    assert result["status"] == "unsupported" and "artifact" not in result
    assert [r["id"] for r in result["report"]["effects"] if r["mode"] == "unsupported"] == ["mask", "light"]
    assert before == set(tmp_path.rglob("*"))


def test_capcut_space_and_collisions():
    from clipflow.animation.fusion import lua, setting

    t = {"id": "move", "kind": "transform", "params": {"offset_x": .3, "offset_y": -.1, "scale": 1.1}}
    plan = make_plan(t)
    layout, _ = capcut_layout(plan, plan.effects[1])
    assert layout == {"position_x": .6, "position_y": .2, "scale_x": 1.1, "scale_y": 1.1, "rotation": 0}
    assert not preflight(make_plan(t, {**t, "id": "move2"}), "capcut")["supported"]
    assert preflight(plan, "fusion")["supported"]
    assert "path.X = 0.8" in lua(plan) and "path.Y = 0.6" in lua(plan)
    assert "Y = Input { Value = 0.6 }" in setting(plan)
    assert preflight(make_plan({"id": "off", "kind": "grain", "enabled": False}), "fusion")["supported"]


def test_hold_and_time_window():
    plan = make_plan({"id": "hit", "kind": "invert", "start": 7, "end": 9,
                      "mix": {"keys": [{"at": 0, "value": 1, "hold": True}, {"at": 1, "value": 0}]}})
    layer = payload(plan, Path("clip.mp4"))["layers"][1]
    assert [p["t"] for p in layer["mix"]["points"]] == pytest.approx([7/30, 9/30])
    assert layer["mix"]["points"][0]["outType"] == "HOLD"
    assert preflight(plan, "after_effects")["supported"]
    assert not preflight(plan, "capcut")["supported"]


@pytest.mark.skipif(not shutil.which("node"), reason="Requires Node.js for JSX mock")
def test_jsx_runs_against_property_double(tmp_path):
    plan = make_plan({"id": "hit", "kind": "invert", "start": 2, "end": 3},
                     {"id": "white", "kind": "flash"}, {"id": "zoom", "kind": "transform"})
    ws, path = save(tmp_path, plan)
    artifact = Path(export_animation(ws, path, "after_effects", True)["artifact"])
    mock = """
    var recordings=[], KeyframeInterpolationType={LINEAR:1,BEZIER:2,HOLD:3};
    function KeyframeEase(speed, influence) {this.speed=speed;this.influence=influence;}
    function File(path) {this.exists=true;}
    function ImportOptions() {}
    function prop(name) {
      return {canVaryOverTime:true,property:prop, getSeparationFollower:prop,
        setValuesAtTimes:function(t,v){recordings.push([name,t,v]);this.numKeys=t.length;},
        setTemporalEaseAtKey:function(i,x,y){recordings.push([i,x,y]);},
        setInterpolationTypeAtKey:function(){}, setValue:function(){}, addProperty:prop};
    }
    var app={project:{importFile:function(){return {width:640,height:360,pixelAspect:1,duration:5};},
        items:{addComp:function(){return {layers:{add:prop,addSolid:prop},openInViewer:function(){}};}}},
        beginUndoGroup:function(){},endUndoGroup:function(){}};
    """
    data = subprocess.check_output(["node", "-e", mock + artifact.read_text() +
                                    "\nconsole.log(JSON.stringify(recordings));"], text=True)
    rows = json.loads(data)
    assert rows[0] == ["ADBE Opacity", [0, .5, 1], [0, 100, 0]]
    assert rows[1][2][0] == {"speed": 200, "influence": 25}


def test_after_effects_stdio_environment(monkeypatch, tmp_path):
    from clipflow.application.mcp.animation_ae import _host_environment

    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("COMMONPROGRAMFILES", raising=False)
    assert _host_environment()["COMMONPROGRAMFILES"] == str(tmp_path / "Common Files")
    monkeypatch.setenv("COMMONPROGRAMFILES", str(tmp_path / "existing"))
    assert _host_environment()["COMMONPROGRAMFILES"] == str(tmp_path / "existing")


def test_host_block_and_success(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from clipflow.application.mcp import animation_ae

    plan = make_plan({"id": "blur", "kind": "blur"})
    ws, path = save(tmp_path, plan)
    assert animation_ae.build_project(ws, path, False)["status"] == "approximation_required"
    monkeypatch.setattr(animation_ae, "installed_host", lambda: tmp_path / "AfterFX.com")

    def fake_build(command, **kwargs):
        assert kwargs["env"]["COMMONPROGRAMFILES"]
        script = Path(command[-1])
        assert command[1:-1] == ["-m", "-noui", "-r"]
        assert script.parent != Path(path).parent
        assert "app.project.numItems" in script.read_text()
        (script.parent / "animation.aep").write_bytes(b"fixture")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(animation_ae.subprocess, "run", fake_build)
    result = animation_ae.build_project(ws, path, True)
    assert result["status"] == "written"
    assert Path(result["project"]).read_bytes() == b"fixture"


@pytest.mark.parametrize("kind,params", [
    ("grade", {"saturation": 1.5}), ("directional_blur", {}), ("hue", {}), ("look", {}),
    ("zoom_blur", {}), ("grain", {}), ("bloom", {}), ("sharpen", {}), ("blur", {}),
    ("pixelate", {}), ("vignette", {}), ("posterize", {}),
])
def test_approximation_report(kind, params):
    plan = make_plan({"id": "test", "kind": kind, "params": params})
    assert preflight(plan, "after_effects")["effects"][-1]["mode"] == "approximate"


def test_native_mask_and_rgb_split_mapping():
    plan = make_plan({"id": "mask", "kind": "invert", "mask": {"shape": "ellipse", "angle_deg": 45}},
                     {"id": "rgb", "kind": "rgb_split"})
    report = preflight(plan, "after_effects")
    assert report["supported"]
    assert [row["mode"] for row in report["effects"]] == ["editable", "approximate", "approximate"]
    assert payload(plan, Path("clip.mp4"))["layers"][1]["mask"]["angle_deg"] == {"constant": 45}
    linear = make_plan({"id": "mask", "kind": "invert", "mask": {"shape": "linear"}})
    assert not preflight(linear, "after_effects")["supported"]
    assert not preflight(make_plan({"id": "a", "kind": "look", "curves": {"red": [[0, 0], [1, 1]]}}),
                         "after_effects")["supported"]
