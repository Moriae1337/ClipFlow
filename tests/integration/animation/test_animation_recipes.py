import pytest

from clipflow.core.contracts.animation import Animation
from clipflow.core.workspace import Workspace
from clipflow.picture.animation.animation_recipes import PRESETS, expand
from clipflow.picture.animation.edit import Change, revise
from clipflow.picture.animation.snapshots import recipe, save_animation


@pytest.mark.parametrize("name", list(PRESETS)[::3])
def test_replay_named_recipe(tmp_path, name):
    result = recipe(Workspace(tmp_path), 30, name, "", 3, "first_")
    initial = Animation(video="v.mp4", frames=40)
    edited = revise(initial, [Change.model_validate(c) for c in result["changes"]])
    assert list(edited.effects) == expand(name, 3, 30, "first_")
    assert edited == Animation.model_validate_json(edited.model_dump_json())
    assert not edited.sample(2) and not edited.sample(33)
    assert edited.sample(18)
    with pytest.raises(ValueError, match="Duplicate"):
        revise(edited, [Change.model_validate(c) for c in result["changes"]])


@pytest.mark.parametrize("length", [60])
def test_discrete_and_continuous_windows(tmp_path, length):
    ws = Workspace(tmp_path)
    (tmp_path / "v.mp4").touch()
    source = Animation(video="v.mp4", frames=30, effects=[
        *expand("one_frame_negative", 0, 30, ""), *expand("impact", 0, 30, "")])
    saved = save_animation(ws, source)
    result = recipe(ws, length, "", saved["path"], 4, "other_")
    plan = Animation(video="v.mp4", frames=length+4, effects=result["effects"])
    active = [i for i in range(length+4) if plan.effects[0].sample(i, plan.frames)]
    assert active == [4 + length // 2]
    assert plan.sample(active[0])[1]["params"]["scale"] == pytest.approx(1.16)
    assert source.effects[0].end == 16
