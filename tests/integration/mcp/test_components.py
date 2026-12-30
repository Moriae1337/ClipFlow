"""Exercise portable components through two independent MCP projects."""

import pytest

from clipflow.core.paths import library_root
from clipflow.core.workspace import Workspace
from clipflow.editing import components
from clipflow.sdk import save_style
from tests.helpers.compact import review as workflow
from tests.helpers.library import TEXT, style_projects

projects = pytest.fixture(style_projects)


def create(root):
    ws = Workspace(root)
    motion = components.save(ws, dict(
        kind="motion", name="Punch", effects=[dict(kind="transform", scale=1.2)],
        motion_blur=dict(samples=4), time_map=dict(keyframes=[
            dict(at=0, source=0, outgoing=dict(speed=0.5)), dict(at=1, source=1)])))
    color = components.save(ws, dict(kind="color", name="Night", exposure=-0.3))
    return [motion["ref"], color["ref"]]


def offer(server):
    return workflow(server, op="publish", video="preview.mp4",
                    why="Boost contrast at 0.1s to separate the road.")["library_offer"]


def test_chat_then_reuse(projects):
    (root, first), (other, _) = projects
    ws = Workspace(other)
    refs = create(root)
    assert not any(components.available(ws, ref, True) for ref in refs)
    proposal = offer(first)
    assert {row["kind"] for row in proposal["items"]} == {"Motion preset", "Color preset"}
    assert not any(components.available(ws, ref, True) for ref in refs)
    result = workflow(first, op="library", offer_id=proposal["offer_id"], selection="all")
    assert len(result["saved"]) == 2
    motion, color = (components.read(ws, ref, True) for ref in refs)
    assert motion.time_map.keyframes[0].outgoing.speed == 0.5
    assert motion.motion_blur.samples == 4
    assert color.exposure == -0.3


def test_style_pins_and_checks_components(projects):
    (root, _), (other, _) = projects
    ws = Workspace(other)
    refs = create(root)
    text = TEXT + " ".join(f"`{ref}`" for ref in refs + refs)
    (root / "style.md").write_text(text + " `motion:invalid`")
    with pytest.raises(ValueError, match="cannot find"):
        save_style(root, name="Night", style="style.md")
    assert not any(components.available(ws, ref, True) for ref in refs)
    (root / "style.md").write_text(text)
    assert save_style(root, name="Night", style="style.md")["shared_effects"] == refs
    assert all(components.available(ws, ref, True) for ref in refs)
    next((library_root() / "color-presets").glob("*.json")).write_text("{}")
    with pytest.raises(ValueError, match="validation"):
        save_style(root, name="Night", style="style.md", replace=True)


def test_selection_rechecks_revision(projects):
    (root, first), (other, _) = projects
    ws = Workspace(other)
    motion, color = create(root)
    proposal = offer(first)
    next((root / ".clipflow-library/motion-presets").glob("*.json")).write_text("{}")
    choices = {row["kind"]: row["number"] for row in proposal["items"]}
    result = workflow(first, op="library", offer_id=proposal["offer_id"],
                      selection=[choices["Motion preset"], choices["Color preset"]])
    assert result["unavailable"] == [choices["Motion preset"]]
    assert not components.available(ws, motion, True)
    assert components.read(ws, color, True).name == "Night"


def test_direct_publish(projects):
    (root, first), (other, _) = projects
    preset = dict(kind="color", name="Edges", vignette={"intensity": 0.25}, exposure=-0.3)
    ws = Workspace(root)
    ref = components.save(ws, preset)["ref"]
    assert components.publish(ws, ref) == {"ref": ref}
    saved = components.read(Workspace(other), ref, True)
    assert saved.vignette.intensity == 0.25 and saved.exposure == -0.3


def test_reject_invalid_preset(projects):
    for preset in (
        dict(kind="color", name="No grade"), dict(kind="color", name="Bad", contrast=5),
        dict(kind="motion", name="Empty"), dict(kind="motion", name="Bad", effects=[dict(kind="python")]),
    ):
        with pytest.raises(ValueError):
            components.save(Workspace(projects[0][0]), preset)
