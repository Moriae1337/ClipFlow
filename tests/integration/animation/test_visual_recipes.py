"""Expand reusable visual recipes and animation files in a workspace."""

import pytest

from clipflow.core.contracts.animation import Animation
from clipflow.core.workspace import Workspace
from clipflow.picture.animation.snapshots import recipe
from clipflow.picture.effects.custom_recipes import load_custom, save_custom


def test_visual_recipe_contexts(tmp_path):
    ws = Workspace(tmp_path)
    saved = save_custom(ws, name="Shake", fps=30, frames=12, stack={"effects": [{"kind": "camera_shake"}]})
    key = saved["id"]
    revision = saved["revision"]
    stack = load_custom(ws, key, revision=revision, frames=5, as_stack=True)
    cut = load_custom(ws, key, frames=5, after_clip=2)
    assert stack["stack"] == cut["transition"]["post"]
    assert cut["transition"]["after_clip"] == 2
    push = save_custom(ws, name="Push", fps=30, frames=12, visual=dict(mode="over", surface=dict(kind="slide")))
    over = load_custom(ws, key=push["id"], frames=5, after_clip=0)
    assert over["required_at_cut"] == {"left_tail": 3, "right_head": 2}
    assert "left_tail" not in over["transition"]
    with pytest.raises(ValueError, match="revision"):
        load_custom(ws, key, frames=5, revision="stale", after_clip=0)
    with pytest.raises(ValueError, match="post-only"):
        load_custom(ws, key=push["id"], frames=5, as_stack=True)


def test_animation_file_placement(tmp_path):
    (tmp_path / "shot.mp4").touch()
    plan = Animation(video="shot.mp4", frames=10, effects=[dict(id="pulse", kind="flash")])
    (tmp_path / "shot.animation.json").write_text(plan.model_dump_json())

    ws = Workspace(tmp_path)
    shifted = recipe(ws, path="shot.animation.json", frames=5, start=3, prefix="a_")
    assert (shifted["start"], shifted["end"]) == (3, 8)
    effect, = shifted["effects"]
    assert (effect["id"], effect["start"], effect["end"]) == ("a_pulse", 3, 8)


def test_recipe_timing_warnings(tmp_path):
    ws = Workspace(tmp_path)
    stack = dict(effects=[dict(kind="camera_shake", cycles=4)])
    saved = save_custom(ws, name="Pulse", fps=60, frames=24, stack=stack)
    args = dict(key=saved["id"], frames=5)
    result = load_custom(ws, **args, as_stack=True)
    cut = load_custom(ws, **args, after_clip=0)
    assert result["timing_warnings"] == cut["timing_warnings"]
    assert [w["code"] for w in result["timing_warnings"]] == ["sampling_risk"]


def test_custom_recipe_versions(tmp_path):
    ws = Workspace(tmp_path)
    stack = {"effects": [{"kind": "camera_shake", "seed": 7}]}
    args = dict(name="Impact", stack=stack, fps=60, frames=12)
    first = save_custom(ws, **args)
    assert first == save_custom(ws, **args)
    stack["effects"].append({"kind": "chromatic_aberration"})
    second = save_custom(ws, parent=first["id"], **args)
    assert second["parent"] == first["id"] != second["id"]
    old = load_custom(ws, key=first["id"], frames=5, as_stack=True)
    assert len(old["stack"]["effects"]) == 1
    with pytest.raises(ValueError, match="revision"):
        load_custom(ws, key=second["id"], frames=5, after_clip=1, revision=first["revision"])
    (tmp_path / second["path"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="Modified"):
        load_custom(ws, key=second["id"], frames=5, after_clip=1)
