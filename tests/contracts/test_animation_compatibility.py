import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from clipflow.animation.after_effects import jsx
from clipflow.animation.fusion import lua, setting
from clipflow.animation.interchange import LUT_KINDS, capcut_layout, compatibility, lut_option, preflight
from clipflow.animation.model import CONTROLS, Animation
from clipflow.application.mcp.animation import load_animation, save_animation
from clipflow.application.mcp.animation_package import _cube, package
from clipflow.application.mcp.workspace import Workspace
from tests.helpers.paths import PROJECT_ROOT


def clip(kind, **opts):
    return Animation(video="clip.mp4", frames=30, effects=[{"kind": kind, "id": "a", **opts}])


@pytest.mark.parametrize("kind", sorted(CONTROLS))
@pytest.mark.parametrize("target", ["fusion", "after_effects", "capcut"])
def test_exact_default_mapping(kind, target, tmp_path):
    plan = clip(kind)
    row = compatibility()[kind]
    report = preflight(plan, target)
    assert row[target] == report["effects"][0]["mode"]
    assert not report["host_verified"]
    doc = (PROJECT_ROOT / "docs/effect-compatibility.md").read_text(encoding="utf8")
    prefix = f"| `{kind}` | " + " | ".join(row.values()) + " |"
    assert doc.count(prefix) == 1
    if report["supported"]:
        if target == "fusion":
            assert "CF1_a" in setting(plan) and "CF_a" in lua(plan)
        elif target == "after_effects":
            assert f'"kind": "{kind}"' in jsx(plan, tmp_path / "clip.mp4")
        else:
            assert capcut_layout(plan, plan.effects[0])[0]
    else:
        assert report["effects"][0]["reason"]


@pytest.mark.parametrize("rate", [(24, 1), (30, 1), (60, 1), (30000, 1001)])
@pytest.mark.parametrize("frame", [0, 12, 29])
def test_capcut_window_samples(rate, frame):
    plan = Animation(video="clip.mp4", frames=30, rate={"numerator": rate[0], "denominator": rate[1]},
                     effects=[{"id": "pulse", "kind": "opacity", "start": frame, "end": frame+1,
                               "mix": .6, "params": {"value": 0}}])
    layout, metrics = capcut_layout(plan, plan.effects[0])
    keys = layout["alpha.keyframes"]
    times = np.arange(30) * 1000 / float(plan.rate.fps)
    actual = np.interp(times, [k["time.ms"] for k in keys], [k["value"] for k in keys])
    expected = np.ones(30)
    expected[frame] = .4
    np.testing.assert_allclose(actual, expected, atol=.01)
    assert metrics["alpha"]["max_linear_error"] <= .01


def test_hold_and_rejections(tmp_path):
    held = {"keys": [{"at": 0, "value": 1, "hold": True}, {"at": .5, "value": 0}, {"at": 1, "value": 0}]}
    assert preflight(clip("opacity", params={"value": held}), "capcut")["supported"]
    assert not preflight(clip("transform", mix=.5), "capcut")["supported"]
    for plan in [clip("grade", mix=held), clip("invert", end=1), clip("look", mask={"shape": "ellipse"}),
                 clip("vignette"), clip("sharpen", enabled=False)]:
        with pytest.raises(ValueError):
            _cube(plan, tmp_path / "wrong.cube")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", sorted(CONTROLS))
def test_cube_eligibility(kind):
    assert lut_option(clip(kind))["supported"] == (kind in LUT_KINDS)


def test_package_controls(tmp_path):
    w = Workspace(tmp_path)
    (tmp_path / "clip.mp4").write_bytes(b"test")
    saved = save_animation(w, clip("grade", params={"exposure": -.25}))
    path, rev = saved["path"], saved["revision"]
    with pytest.raises(ValueError, match="Revision"):
        package(w, path, "stale", "fusion", True, False, False)
    denied = package(w, path, rev, "capcut", False, False, False)
    assert denied["status"] == "recipe_only"
    with ZipFile(denied["archive"]) as z:
        assert set(z.namelist()) == {"clip.animation.json", "README.txt", "report.json"}
    for target in ["fusion", "after_effects", "capcut"]:
        result = package(w, path, rev, target, True, False, True)
        with ZipFile(result["archive"]) as z:
            assert z.testzip() is None and "look.cube" in z.namelist()
            assert z.read("media.mp4") == b"test"
            assert "result.mp4" not in z.namelist()
            if target == "after_effects":
                assert b"$.fileName" in z.read("import.jsx")
            if target == "fusion":
                assert b"c:Paste" in z.read("attach.lua")
            moved = tmp_path / target
            z.extractall(moved)
            assert load_animation(Workspace(moved), "clip.animation.json").video == "media.mp4"
            assert json.loads(z.read("report.json"))["revision"] == rev


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_flatten_is_explicit_and_lut_readable(tmp_path):
    w = Workspace(tmp_path)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x48:r=30:d=1",
                    str(tmp_path / "clip.mp4")], check=True)
    saved = save_animation(w, clip("invert"))
    result = package(w, saved["path"], saved["revision"], "capcut", True, True, False)
    assert result["delivery"] == ["lut", "video"]
    folder = Path(result["directory"])
    assert not (folder / "media.mp4").exists()
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "clip.mp4"),
                                   "-vf", "lut3d=look.cube:interp=tetrahedral", "-frames:v", "1",
                                   "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], cwd=folder)
    assert raw[0] < 5 and min(raw[1:3]) > 249
    assert (folder / "result.mp4").stat().st_size > 0


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_strength_layers(tmp_path):
    from clipflow.rendering.animation_video import frame_count, has_audio

    w = Workspace(tmp_path)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x54:r=30:d=1.5",
                    "-f", "lavfi", "-i", "sine=duration=1.5", str(tmp_path / "clip.mp4")], check=True)
    plan = Animation(video="clip.mp4", frames=30, source_start=.2, effects=[
        {"id": "first", "kind": "grade", "params": {"saturation": .7}},
        {"id": "last", "kind": "invert", "start": 5, "end": 25, "mask": {"shape": "ellipse"},
         "mix": {"keys": [{"at": 0, "value": .2}, {"at": 1, "value": .8}]}},
        {"id": "disabled", "kind": "blur", "enabled": False},
    ])
    saved = save_animation(w, plan)
    result = package(w, saved["path"], saved["revision"], "capcut", True, True, False, True)
    assert result["layers"]["effect"] == "last" and result["layers"]["baked_prefix"] == ["first"]
    folder = Path(result["directory"])
    base, top = folder / "base.mp4", folder / "overlay.mp4"
    assert has_audio(base) and not has_audio(top)
    assert frame_count(base) == frame_count(top) == 30
    restored = load_animation(Workspace(folder), "overlay.animation.json")
    assert restored.source_start == 0
    assert restored.sample(15)[0]["params"]["value"] == pytest.approx(.5)
    keys = json.loads((folder / "overlay-layout.json").read_text())["alpha.keyframes"]
    alpha = np.interp(np.arange(30) * 1000 / 30, [k["time.ms"] for k in keys], [k["value"] for k in keys])

    def read(path):
        pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-pix_fmt", "rgb24",
                                          "-f", "rawvideo", "pipe:1"])
        return np.frombuffer(pixels, np.uint8).reshape(30, -1)

    simulated = read(base) * (1 - alpha[:, None]) + read(top) * alpha[:, None]
    assert np.mean(np.abs(simulated - read(folder / "result.mp4"))) < 5
