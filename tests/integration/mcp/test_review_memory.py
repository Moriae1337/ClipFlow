"""Verify visual comparisons across independent compact server sessions."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from clipflow.application.mcp import review_memory
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.compact import create_compact_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def editor(root):
    return create_compact_server(SimpleNamespace(workspace=Workspace(root)))


def call(server, action, **options):
    parts = asyncio.run(server.call_tool("review_edit", dict(action=action, options=options)))
    return json.loads(parts[0].text)


@pytest.fixture
def scene(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np

    for name, color in [("base", 25), ("first", 110), ("second", 220)]:
        with av.open(str(tmp_path / f"{name}.mp4"), "w") as stream:
            track = stream.add_stream("libx264", rate=24)
            track.width, track.height = 160, 90
            for index in range(14):
                pixels = np.full((90, 160, 3), color + index, np.uint8)
                stream.mux(track.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
            stream.mux(track.encode())
    return dict(baseline="base.mp4", candidate="first.mp4", focus="hand", intent="Read the grip",
                timestamps=[0.125, 0.25])


def test_compare_resume_retry_then_keep_previous_after_restart(tmp_path, scene):
    server = editor(tmp_path)
    guide = asyncio.run(server.call_tool("project_context", {"guide_for": "review_edit"}))
    assert set(json.loads(guide[0].text)["actions"]) >= {"compare", "record", "memory", "frames"}
    for action in ("compare", "record", "memory"):
        info = asyncio.run(server.call_tool("project_context", {"guide_for": "review_edit", "action": action}))
        assert json.loads(info[0].text)["options"]["additionalProperties"] is False
    parts = asyncio.run(server.call_tool("review_edit", dict(action="compare", options=scene)))
    assert [p.type for p in parts] == ["text", "text", "image", "text", "image"]
    assert parts[2].data != parts[4].data
    result = json.loads(parts[0].text)
    assert result["decision"] is None and result["sampled_times"] == scene["timestamps"]
    key = result["comparison"]
    assert call(server, "compare", **scene)["comparison"] == key
    pending = call(editor(tmp_path), "memory", baseline="base.mp4")["trials"]
    assert len(pending) == 1 and pending[0]["decision"] is None
    decision = dict(comparison=key, choice="retry", observation="Highlight obscures the grip")
    with pytest.raises(ToolError, match="next_change"):
        call(server, "record", **decision)
    decision.update(next_change="Move glow behind the hand")
    saved = call(server, "record", **decision)
    assert saved == call(editor(tmp_path), "record", **decision)
    with pytest.raises(ToolError, match="different decision"):
        call(server, "record", comparison=key, choice="tie", observation="Changed my mind")
    new = call(editor(tmp_path), "compare", **dict(scene, candidate="second.mp4"))
    assert new["previous"]["decision"] == saved["decision"]
    assert new["decision"] is None
    call(server, "record", comparison=new["comparison"], choice="baseline", observation="Hand clearer before")
    latest = call(server, "memory", baseline="base.mp4")["trials"]
    assert len(latest) == 1 and latest[0]["decision"]["choice"] == "baseline"
    history = call(server, "memory", baseline="base.mp4", focus="hand")["trials"]
    assert [r["comparison"] for r in history] == [new["comparison"], key]
    assert not list(tmp_path.rglob("*.look.json"))


def test_stale_or_missing_renders_do_not_inherit_decisions(tmp_path, scene):
    server = editor(tmp_path)
    key = call(server, "compare", **scene)["comparison"]
    (tmp_path / "first.mp4").write_bytes((tmp_path / "second.mp4").read_bytes())
    with pytest.raises(ToolError, match="changed"):
        call(server, "record", comparison=key, choice="candidate", observation="Clear")
    assert not call(server, "memory", baseline="base.mp4")["trials"][0]["candidate_current"]
    (tmp_path / "base.mp4").write_bytes(b"changed")
    assert call(server, "memory", baseline="base.mp4")["trials"] == []
    other = tmp_path / "another"
    other.mkdir()
    with pytest.raises(ToolError, match="Unknown comparison"):
        call(editor(other), "record", comparison=key, choice="tie", observation="Same")


@pytest.mark.parametrize("override", [
    {"candidate": "../outside.mp4"}, {"timestamps": [0.2, 0.1]}, {"timestamps": [0.1, 0.101]},
    {"timestamps": [0.1, 9]}, {"candidate": "base.mp4"}, {"intent": " "}, {"unknown": True},
])
def test_invalid_comparison_leaves_no_trial(tmp_path, scene, override):
    with pytest.raises(ToolError):
        call(editor(tmp_path), "compare", **dict(scene, **override))
    assert not (tmp_path / "output").exists()


def test_mutation_during_sampling_is_rejected(tmp_path, scene, monkeypatch):
    def sample(path, times):
        if path.name == "first.mp4":
            path.write_bytes(b"changed")
        return dict(sheets=[b"jpeg"], frame_indices=[3, 6], sampled_times=times)

    monkeypatch.setattr(review_memory, "inspect_frames", sample)
    with pytest.raises(ToolError, match="changed while sampling"):
        call(editor(tmp_path), "compare", **scene)
    assert not (tmp_path / "output").exists()


def test_summary_groups_by_focus_and_bounds_each_page(tmp_path, scene, monkeypatch):
    def sample(path, times):
        return dict(sheets=[b"jpeg"], frame_indices=[3, 6], sampled_times=times)

    monkeypatch.setattr(review_memory, "inspect_frames", sample)
    server = editor(tmp_path)
    for i in range(6):
        trial = call(server, "compare", **dict(scene, focus=f"join-{i}"))
    call(server, "record", comparison=trial["comparison"], choice="tie", observation="No visible gain")
    summary = call(server, "memory", baseline="base.mp4")
    assert summary["next_offset"] == 5
    assert len(summary["trials"]) == 5
    assert summary["trials"][0]["next"].startswith("Stop")
    assert summary["trials"][1]["decision"] is None
    page = call(server, "memory", baseline="base.mp4", offset=5)
    assert [t["focus"] for t in page["trials"]] == ["join-0"]
    assert page["next_offset"] is None


def test_different_clocks_cannot_be_recorded_as_aligned(tmp_path, scene, monkeypatch):
    def sample(path, times):
        actual = times if path.name == "base.mp4" else [0.12, 0.24]
        return dict(sheets=[b"jpeg"], frame_indices=[3, 6], sampled_times=actual)

    monkeypatch.setattr(review_memory, "inspect_frames", sample)
    with pytest.raises(ToolError, match="clocks differ"):
        call(editor(tmp_path), "compare", **scene)
    assert not (tmp_path / "output").exists()
