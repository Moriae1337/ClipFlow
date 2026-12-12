import pytest

from clipflow.animation.fusion import attach_script, lua, setting
from clipflow.animation.interchange import FUSION_CUSTOM, preflight
from clipflow.animation.model import Animation


def clip(kind, **kwargs):
    return Animation(video="clip.mp4", frames=30, effects=[{"id": "test", "kind": kind, **kwargs}])


@pytest.mark.parametrize("kind", sorted(FUSION_CUSTOM))
@pytest.mark.parametrize("frame", [0, 15, 29])
def test_window_and_gate(kind, frame):
    plan = clip(kind, start=frame, end=frame + 1, mix=.65)
    assert preflight(plan, "fusion")["effects"][0]["mode"] == "approximate"
    for source, origin in [(setting(plan), ""), (lua(plan), "first + ")]:
        assert f"[{origin}{frame}] = {{1, Flags = {{StepIn = true}}" in source
        assert f"[{origin}{frame + 1}] = {{0, Flags = {{StepIn = true}}" in source
        assert "NumberIn1" in source and "0.65" in source
    assert not preflight(clip(kind, mask={"shape": "ellipse"}), "fusion")["supported"]


def test_local_grade_curve_and_guarded_attach():
    curve = {"keys": [{"at": 0, "value": 0}, {"at": .5, "value": -.25}, {"at": 1, "value": 0}]}
    plan = clip("grade", start=5, end=15, params={"exposure": curve})
    group = setting(plan)
    assert "CF1_test_NumberIn2" in group and "[10.0] = {-0.25" in group
    assert "[first + 10.0] = {-0.25" in lua(plan)
    assert "Intermediate1" in group and "0.2126*i1" in group
    attach = attach_script(plan)
    assert group in attach and attach.index("Existing effects detected") < attach.index("c:Paste")
    assert "COMPN_RenderEnd==29" in attach and "dst.Input:ConnectTo(original)" in attach
    assert "c:Unlock()" in attach and "SaveProject" not in attach


def test_refuse_unsupported_custom_controls():
    plan = clip("look", curves={"red": [[0, 0], [1, .5]]})
    assert not preflight(plan, "fusion")["supported"]
    held = {"keys": [{"at": 0, "value": 0, "hold": True}, {"at": 1, "value": 1}]}
    assert not preflight(clip("flash", mix=held), "fusion")["supported"]


@pytest.mark.parametrize("frame", [0, 15, 29])
def test_opacity_window_with_independent_strength(frame):
    curve = {"keys": [{"at": 0, "value": .25}, {"at": 1, "value": .75}]}
    plan = clip("opacity", start=frame, end=frame + 1, mix=.4, params={"value": curve})
    assert preflight(plan, "fusion")["supported"]
    for source, origin in [(setting(plan), ""), (lua(plan), "first + ")]:
        assert f"[{origin}{frame}] = {{1, Flags = {{StepIn = true}}" in source
        assert f"[{origin}{frame + 1}] = {{0, Flags = {{StepIn = true}}" in source
        assert f"[{origin}{frame}.0] = {{0.25" in source
        assert "NumberIn2" in source and "0.4" in source and "r1+n2*(r1*n1-r1)" in source


def test_hue_rotation_uses_separate_degree_and_strength_controls():
    curve = {"keys": [{"at": 0, "value": -90}, {"at": 1, "value": 720}]}
    plan = clip("hue", start=5, end=15, mix=.65, params={"degrees": curve})
    for source, origin in [(setting(plan), ""), (lua(plan), "first + ")]:
        assert "Intermediate3" in source and "n2/60" in source
        assert f"[{origin}5.0] = {{-90.0" in source and f"[{origin}15.0] = {{720.0" in source
        assert "i3+4" in source and "i3+2" in source and "0.65" in source
