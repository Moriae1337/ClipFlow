"""Exercise portable components through two independent MCP projects."""

import asyncio
import json
import subprocess

import numpy as np
import pytest
import soundfile as sf
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.core.contracts.plan import TimelineClip
from clipflow.core.paths import library_root
from tests.integration.mcp.test_codex_workflow import call as workflow
from tests.integration.mcp.test_styles import TEXT, call, projects


def mix(server, action, **options):
    reply = asyncio.run(server.call_tool("mix_audio", dict(action=action, options=options)))
    return json.loads(reply[0].text)


def create(server):
    motion = call(server, "save_component", preset=dict(
        kind="motion", name="Punch", effects=[dict(kind="transform", scale=1.2)],
        motion_blur=dict(samples=4), time_map=dict(keyframes=[
            dict(at=0, source=0, outgoing=dict(speed=0.5)), dict(at=1, source=1)])))
    color = call(server, "save_component", preset=dict(kind="color", name="Night", exposure=-0.3))
    dsp = mix(server, "save_dsp", recipe={"format": "clipflow.audio-dsp/1",
                                         "nodes": [dict(op="scale", source=0, factor=0.5)]})
    return [item["ref"] for item in (motion, color, dsp)]


def offer(server):
    return workflow(server, op="publish", task_scope="targeted", video="preview.mp4",
                    why="Boost contrast at 0.1s to separate the road.")["library_offer"]


def test_chat_then_reuse(projects):
    (root, first), (other, second) = projects
    refs = create(first)
    assert call(second, "components") == {"components": []}
    proposal = offer(first)
    assert {row["kind"] for row in proposal["items"]} == {"Audio DSP", "Motion preset", "Color preset"}
    assert call(second, "components") == {"components": []}
    result = workflow(first, op="library", offer_id=proposal["offer_id"], selection="all")
    assert len(result["saved"]) == 3
    assert {row["ref"] for row in call(second, "components")["components"]} == set(refs)
    assert len(call(first, "components")["components"]) == 3
    update = call(second, "component", ref=refs[0], duration=2, source_start=5, source_end=9)["clip_update"]
    clip = TimelineClip(asset_path="road.mp4", timeline_start=1, timeline_end=3, source_start=5, source_end=9, **update)
    assert clip.time_map.keyframes[0].outgoing.speed == 1
    assert clip.effect_stack.motion_blur.samples == 4
    assert call(second, "component", ref=refs[1])["grade"]["exposure"] == -0.3
    sf.write(other / "hit.wav", np.full(400, 0.5), 8000, subtype="PCM_16")
    processed = mix(second, "process", recipe_id=refs[2].split(":")[1], audio="hit.wav", measure_only=True)
    assert processed["output_levels"]["peak"] == 0.25


def test_style_pins_and_checks_components(projects):
    (root, first), (_, second) = projects
    refs = create(first)
    text = TEXT + " ".join(f"`{ref}`" for ref in refs + refs)
    (root / "style.md").write_text(text + " `motion:invalid`")
    with pytest.raises(ToolError, match="cannot find"):
        call(first, "save_style", name="Night", style="style.md")
    assert not call(second, "components")["components"]
    (root / "style.md").write_text(text)
    assert call(first, "save_style", name="Night", style="style.md")["shared_effects"] == refs
    assert [row["ref"] for row in call(second, "style", name="Night")["components"]] == refs
    next((library_root() / "color-presets").glob("*.json")).write_text("{}")
    assert call(second, "style", name="Night")["missing"] == [refs[1]]


def test_selection_rechecks_revision(projects):
    (root, first), (_, second) = projects
    create(first)
    proposal = offer(first)
    next((root / ".clipflow-library/motion-presets").glob("*.json")).write_text("{}")
    choices = {row["kind"]: row["number"] for row in proposal["items"]}
    result = workflow(first, op="library", offer_id=proposal["offer_id"],
                      selection=[choices["Motion preset"], choices["Audio DSP"]])
    assert result["unavailable"] == [choices["Motion preset"]]
    assert [row["name"] for row in call(second, "components")["components"]] == ["Gain ×0.5"]


def test_direct_publish_and_grade_by_ref(projects):
    (_, first), (other, second) = projects
    preset = dict(kind="color", name="Edges", vignette={"intensity": 0.25}, exposure=-0.3)
    ref = call(first, "save_component", preset=preset)["ref"]
    assert call(first, "publish_component", ref=ref) == {"ref": ref}
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x64:r=24:d=0.25",
                    "-vf", "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                    "-c:v", "ffv1", str(other / "gray.mkv")], check=True)
    preview = call(second, "grade", ref=ref, video="gray.mkv", start=0, end=0.2, exposure=0.5)
    assert preview["vignette"]["intensity"] == 0.25 and preview["exposure"] == 0.5
    assert (other / preview["preview"]).stat().st_size > 0
    assert call(second, "component", ref=ref)["grade"]["exposure"] == -0.3


@pytest.mark.parametrize("preset", [
    dict(kind="color", name="No grade"), dict(kind="color", name="Bad", contrast=5),
    dict(kind="motion", name="Empty"), dict(kind="motion", name="Bad", effects=[dict(kind="python")]),
])
def test_reject_invalid_preset(projects, preset):
    with pytest.raises(ToolError):
        call(projects[0][1], "save_component", preset=preset)
