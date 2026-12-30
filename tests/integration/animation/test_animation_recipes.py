import pytest

from clipflow.core.contracts.animation import Animation
from clipflow.core.workspace import Workspace
from clipflow.picture.animation.snapshots import recipe, snapshot


def test_saved_animation_preserves_single_frames_and_normalized_curves(tmp_path):
    workspace = Workspace(tmp_path)
    (tmp_path / "v.mp4").touch()
    scale = dict(keys=[dict(at=0, value=1), dict(at=1, value=1.4)])
    source = Animation(video="v.mp4", frames=30, effects=[
        dict(id="flash", kind="flash", start=15, end=16),
        dict(id="zoom", kind="transform", params=dict(scale=scale)),
    ])
    saved = snapshot(tmp_path, source)
    result = recipe(workspace, 60, saved["path"], 4, "other_")
    plan = Animation(video="v.mp4", frames=65, effects=result["effects"])
    assert [effect.id for effect in plan.effects] == ["other_flash", "other_zoom"]
    assert not plan.sample(3) and not plan.sample(64)
    assert [i for i in range(plan.frames) if plan.effects[0].sample(i, plan.frames)] == [34]
    assert plan.sample(34)[1]["params"]["scale"] == pytest.approx(1.2)
    assert source.effects[0].end == 16
    with pytest.raises(ValueError, match="must be unique"):
        Animation(video="v.mp4", frames=65, effects=result["effects"] * 2)


def test_saved_animation_rejects_collapsed_windows(tmp_path):
    workspace = Workspace(tmp_path)
    (tmp_path / "v.mp4").touch()
    source = Animation(video="v.mp4", frames=30, effects=[dict(id="flash", kind="flash", end=2)])
    saved = snapshot(tmp_path, source)
    with pytest.raises(ValueError, match="flash collapses"):
        recipe(workspace, 1, saved["path"], 0, "")
