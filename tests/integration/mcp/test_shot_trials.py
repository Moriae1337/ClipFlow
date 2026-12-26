"""Exercise short paths from source discovery to sound and picture comparisons."""

import asyncio
import json
from unittest.mock import Mock

import pytest

from clipflow.agent.mcp.server import create_server
from tests.integration.mcp.test_iteration_tools import make_media
from tests.integration.mcp.test_vfx_catalog import video

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.agent.jobs import EditJobs
from clipflow.core.workspace import Workspace


@pytest.fixture
def editor(tmp_path, monkeypatch):
    for key in ("DATA", "LIBRARY", "CACHE"):
        monkeypatch.setenv(f"CLIPFLOW_{key}_DIR", str(tmp_path / key))
    monkeypatch.setenv("CLIPFLOW_SCOPED_INSPECTION", "1")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        yield create_server(jobs)
    finally:
        jobs.close()


def request(editor, name, **arguments):
    result = asyncio.run(editor.call_tool(name, arguments))
    return json.loads(result[0].text), [part.data for part in result if part.type == "image"]


def test_trial_matches_explicit_builtins_on_the_same_frames(editor, tmp_path):
    video(tmp_path)
    intent = "punch impact recoil"
    query = dict(intent=intent, types=["vfx"], scope="builtin", placement="shot", fast=True, images=False, limit=2)
    page, _ = request(editor, "compose_layers", action="catalog", options=query)
    args = dict(video="cut.mp4", start_frame=1, duration_frames=12)
    ids = [item["id"] for item in page["items"]]
    assert len(ids) == 2
    direct, sheets = request(editor, "compose_layers", action="audition", options=dict(args, intent=intent))
    explicit, originals = request(editor, "compose_layers", action="audition",
                                  options=dict(args, candidates=ids, combine=False))
    assert sheets and sheets == originals
    assert direct["items"] == explicit["items"]
    result, sheets = request(editor, "compose_layers", action="audition",
                             options=dict(args, intent="hotspots", images=False))
    assert "bloom" in {item["id"] for item in result["items"]}
    assert not sheets
    for invalid in ({}, {"intent": " "}, {"intent": intent, "candidates": ids},
                    {"intent": intent, "cut_frame": 6}, {"intent": intent, "combine": True}):
        with pytest.raises(ToolError):
            request(editor, "compose_layers", action="audition", options=dict(args, **invalid))


def test_guides_cover_fields_before_the_first_trial(editor):
    names = ["@audition", "inspect_scene.view", "plan_cut", "plan_cut.plan", "inspect_media.frames",
             "inspect_media.listen", "inspect_media.measure", "export_edit.project.Bloom",
             "export_edit.project.Opacity", "export_edit.project.Transform"]
    report, _ = request(editor, "project_context", guides=names)
    guides = report["guides"]
    assert all("fields" in row for row in guides.values())
    assert "intent" in guides["compose_layers.audition"]["fields"]
    assert "rife" in guides["explore_motion.compare"]["fields"]["interpolation"]
    assert "box" in guides["compose_layers.segment"]["required"]
    assert "options" not in guides["inspect_scene.view"]["fields"]
    assert guides["plan_cut"] == guides["plan_cut.plan"]
    assert guides["export_edit.project.Bloom"]["definition"] == "LightEffect"
    assert "reference" in guides["inspect_media.measure"]["fields"]


def test_measure_reference_stays_in_scope(editor, tmp_path):
    folder = tmp_path / "input"
    folder.mkdir(exist_ok=True)
    make_media(folder)
    args = dict(action="measure", path="input/media.mp4")
    levels, _ = request(editor, "inspect_media", **args, options={})
    assert levels["target"]["full_file"] and 1.9 < levels["target"]["actual_end_s"] < 2.1
    options = dict(start=0, end=2, marks=[dict(preview_start=1, preview_end=1.5)])
    result, _ = request(editor, "inspect_media", **args, options=dict(options, reference=args["path"]))
    assert "comparison" in result and "reference" in result["marks"][0]
    for name in ("../media.mp4", "input/../media.mp4", "shared:sfx/a.wav", "https://example.org/x"):
        with pytest.raises(ToolError, match="workspace media"):
            request(editor, "inspect_media", **args, options=dict(options, reference=name))
    with pytest.raises(ToolError, match="30 seconds"):
        request(editor, "inspect_media", **args, options=dict(options, end=31))


def test_metadata_and_music_prefix_defaults():
    jobs = Mock()
    jobs.source_seconds.return_value = 20
    jobs.prepare_source.return_value = {"state": "done"}
    jobs.look_source.return_value = {"shots": [], "sheets": []}
    jobs.look_song.return_value = {"state": "done"}
    server = create_server(jobs)
    request(server, "inspect_scene", video="source.mp4", include_frames=False)
    jobs.look_source.assert_called_once_with("source.mp4", 0, 20, include_frames=False)
    request(server, "inspect_music", audio="song.wav", end=20)
    jobs.look_song.assert_called_once_with("song.wav", 0, 20)


def test_long_listen_matches_explicit_windows():
    from clipflow.agent.mcp.tools.scoped_inspection import _options

    path = "input/a.wav"
    spans = [[2, 17], [17, 22]]
    assert _options("listen", path, dict(start=2, end=22)) == _options("listen", path, dict(ranges=spans))
    with pytest.raises(ValueError):
        _options("listen", path, dict(start=0, end=46))


def test_whole_transcript_uses_bounded_ranges(tmp_path):
    from clipflow.agent.mcp.tools.scoped_inspection import _catalog

    (tmp_path / "input").mkdir()
    (tmp_path / "input/a.mp4").touch()
    jobs = Mock(workspace=Workspace(tmp_path))
    jobs.workspace.catalog = Mock(return_value=tmp_path / "input/a.mp4")
    jobs.source_seconds.return_value = 191
    jobs.find_lines.side_effect = lambda path, start, end: [start, end]
    assert _catalog(jobs, "lines", "input/a.mp4", {}) == {"windows": [[0, 120], [120, 191]]}
    jobs.source_seconds.return_value = 361
    with pytest.raises(ValueError, match="three windows"):
        _catalog(jobs, "lines", "input/a.mp4", {})
