"""Official MCP clients can drive edits and receive native image content."""

import json
import sys
from pathlib import Path

import pytest

from clipflow.agent import media_tools
from clipflow.picture.overlays.providers import search_online
from tests.helpers.paths import PROJECT_ROOT

pytest.importorskip("mcp", reason="Protocol checks require the optional MCP extra")

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Frozen migration baseline. Add new names to EXPECTED_TOOLS below.
LEGACY_WITHOUT_DOCS = {
    "animation_catalog",
    "animation_recipe",
    "visual_recipe",
    "save_visual_recipe",
    "list_visual_recipes",
    "animate_cut",
    "check_animation",
    "review_animation",
    "save_effect_program",
    "save_effect_preset",
    "apply_effect_preset",
    "create_animation",
    "inspect_animation",
    "revise_animation",
    "preview_animation",
    "render_animation",
    "analyze_color",
    "apply_cut",
    "cancel_batch",
    "cancel_edit",
    "check_cut",
    "composite_layers",
    "find_lines",
    "get_batch_model_request",
    "get_batch_scene_card",
    "get_batch_status",
    "get_cut_audit_card",
    "get_cut_audit_request",
    "get_edit_status",
    "get_model_request",
    "get_model_requests",
    "get_scene_card",
    "inspect_edit",
    "inspect_frames",
    "render_time_map",
    "align_dialogue",
    "music_cues",
    "shot_cues",
    "render_project",
    "separate_audio",
    "mix_audio",
    "get_capabilities",
    "check_model_weights",
    "narration_capabilities",
    "list_elevenlabs_voices",
    "narrate",
    "list_batch_jobs",
    "list_sfx_providers",
    "list_steps",
    "look_final",
    "look_shot",
    "look_song",
    "look_source",
    "mix_sfx",
    "plan_song",
    "prepare_cut_audit",
    "prepare_source",
    "preview_grade",
    "render_edit",
    "resume_batch",
    "revise_chapter",
    "revise_dialogue",
    "run_step",
    "search_openverse_sfx",
    "search_provider_sfx",
    "search_sfx",
    "search_overlays",
    "search_provider_overlays",
    "inspect_provider_overlay",
    "import_provider_overlay",
    "inspect_overlay",
    "import_overlay",
    "add_overlay",
    "update_layer",
    "inspect_composition",
    "preview_composition",
    "render_composition",
    "combine_masks",
    "refine_mask",
    "inspect_mask",
    "inspect_mask_sequence",
    "activate_mask",
    "list_masks",
    "key_mask",
    "correct_mask",
    "segment_mask",
    "add_adjustment",
    "precompose",
    "start_batch",
    "start_block_map",
    "start_edit",
    "start_song_edit",
    "submit_batch_model_response",
    "submit_cut_audit_response",
    "submit_model_response",
    "submit_model_responses",
    "try_cut",
}


EXPECTED_TOOLS = LEGACY_WITHOUT_DOCS | {
    "audition_sfx", "save_sfx_recipe", "list_sfx_recipes", "inspect_sfx_recipe", "apply_sfx_recipe",
    "save_audio_dsp", "inspect_audio_dsp", "apply_audio_dsp",
    "listen_audio", "inspect_audio",
    "audio_effect_catalog",
    "cut_audio_plan",
    "revise_audio_gain",
    "inspect_audio_plan", "revise_audio_effect",
    "select_source_audio",
    "preview_graphics",
    "inspect_blender_scene",
    "edit_blender_scene",
    "open_blender_session",
    "blender_session_step",
    "close_blender_session",
    "inspect_graphics_source",
    "render_graphics",
    "rerender_graphics",
    "rank_sfx", "index_sfx", "review_reel", "fetch_model_weights", "replace_layer_source",
    "synthesize_sfx",
    "get_job_status", "cancel_job", "get_job_scene_card",
}


def test_reopen_selected_sfx_across_mcp_servers(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    import numpy as np
    import soundfile as sf

    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace
    from tests.helpers.operations_server import create_server

    (tmp_path / "pool").mkdir()
    noise = np.random.default_rng(23).normal(0, 0.02, 48000)
    sf.write(tmp_path / "base.wav", noise, 48000)
    sf.write(tmp_path / "pool/tick.wav", noise[:9600], 48000)

    async def call(server, tool, **args):
        r = await server.call_tool(tool, args)
        return r[1] if isinstance(r, tuple) else json.loads(r[0].text)

    async def check():
        jobs = EditJobs(Workspace(tmp_path))
        try:
            server = create_server(jobs)
            layers = [
                dict(name=n, role="sfx", events=[dict(path="pool/tick.wav", duration=0.14, at=t)])
                for n, t in (("One", -0.1), ("Two", 0))
            ]
            audition = await call(
                server,
                "audition_sfx",
                base="base.wav",
                start=0,
                end=1,
                at=0.5,
                variants=[dict(name="Pair", tracks=layers)],
            )
            base, pair = audition["takes"]
            result = await server.call_tool("listen_audio", dict(path=pair["preview"], start=0, end=1))
            blocks = result[0] if isinstance(result, tuple) else result
            assert blocks[0].type == "audio" and blocks[0].data
            saved = await call(
                server,
                "save_sfx_recipe",
                name="Double",
                path=pair["plan"],
                expected_version=pair["audio_lock"]["version"],
                tracks=["One", "Two"],
                at=0.5,
            )
        finally:
            jobs.close()
        jobs = EditJobs(Workspace(tmp_path))
        try:
            server = create_server(jobs)
            found = await call(server, "list_sfx_recipes", query="double")
            assert found["recipes"][0]["recipe_id"] == saved["recipe_id"]
            checked = await call(server, "inspect_sfx_recipe", recipe_id=saved["recipe_id"])
            assert not checked["source_issues"]
            added = await call(
                server,
                "apply_sfx_recipe",
                path=base["plan"],
                expected_version=base["audio_lock"]["version"],
                recipe_id=saved["recipe_id"],
                recipe_version=checked["recipe_version"],
                at=0.5,
            )
            replay = await call(server, "mix_audio", plan=added["plan"])
            assert replay["audio_lock"]["master_sha256"] == pair["audio_lock"]["master_sha256"]
        finally:
            jobs.close()

    anyio.run(check)


def test_capabilities_distinguish_packages_from_weights(tmp_path, monkeypatch):
    from clipflow.agent import capabilities
    from clipflow.core.workspace import Workspace

    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    monkeypatch.setattr(capabilities, "find_spec", lambda name: None if name == "torch" else object())
    (tmp_path / "rife46.bin").write_bytes(b"fixture")
    report = capabilities.get_capabilities(Workspace(tmp_path))
    assert report["cuda"] is None
    assert report["features"]["interpolation"] == {
        "missing_modules": ["torch"],
        "weights": {"rife": "present", "film": "missing"},
    }


def test_hyperframes_capabilities_do_not_launch_programs(tmp_path, monkeypatch):
    from clipflow.agent.capabilities import get_capabilities
    from clipflow.core.workspace import Workspace

    ws = Workspace(tmp_path)
    monkeypatch.delenv("CLIPFLOW_NODE_EXE", raising=False)
    monkeypatch.delenv("CLIPFLOW_HYPERFRAMES_CLI", raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: pytest.fail("Unexpected process"))
    features = get_capabilities(ws)["features"]
    missing = features["hyperframes"]
    assert not missing["configured"] and "CLIPFLOW_NODE_EXE" in missing["reason"]

    for name, filename in (("CLIPFLOW_NODE_EXE", "node.exe"), ("CLIPFLOW_HYPERFRAMES_CLI", "cli.mjs")):
        path = tmp_path / filename
        path.touch()
        monkeypatch.setenv(name, str(path))
    configured = get_capabilities(ws)["features"]["hyperframes"]
    assert configured["configured"] and not configured["runtime_verified"]
    assert configured["profiles"] == ["lossless", "prores"]
    assert configured["requires_confirmation"] and configured["supports_parameters"]
    assert not missing["mcp_render_available"]
    assert configured["operations"] == ["render_graphics", "rerender_graphics"]
    assert configured["mcp_render_available"] and configured["operation"] == "rerender_graphics"


def test_pixabay_search_is_explicit_cached_and_redacted(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace
    from clipflow.picture.overlays import pixabay as pixabay_overlays

    connection = MagicMock()
    monkeypatch.setattr(pixabay_overlays, "HTTPSConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps({"totalHits": 7, "hits": [{
        "id": 125, "tags": "glass", "user": "artist", "duration": 4,
        "videos": {"large": {"url": "", "size": 0},
                   "small": {"url": "https://cdn.pixabay.com/video/sample.mp4",
                             "width": 640, "height": 360, "size": 1024}},
    }]}).encode()
    jobs = EditJobs(Workspace(tmp_path))
    try:
        def search(provider, query):
            return search_online(jobs.workspace, provider, query, 1, 5)

        monkeypatch.delenv("PIXABAY_API_KEY", raising=False)
        with pytest.raises(ValueError, match="PIXABAY_API_KEY"):
            search("pixabay", "glass")
        secret = "fixture-private-key"
        monkeypatch.setenv("PIXABAY_API_KEY", secret)
        with pytest.raises(ValueError):
            search("pixabay", r"C:\clips\glass.mp4")
        with pytest.raises(ValueError):
            media_tools.search_overlays(jobs.workspace, "glass", None, 1, 5, ["pixabay"])
        connection.assert_not_called()
        cold = search("pixabay", "glass")
        item = cold["results"][0]
        assert cold["next_page"] == 2 and item["asset_id"] == "pixabay:125"
        assert item["source_url"].endswith("/id-125/") and set(item["variants"]) == {"small"}
        assert search("pixabay", "glass") == cold
        assert connection.return_value.request.call_count == 1
        cache, = tmp_path.rglob("*.json")
        assert secret not in cache.read_text(encoding="utf-8")
        monkeypatch.setattr(pixabay_overlays, "time", lambda: cache.stat().st_mtime + 86400)
        response.status = 429
        with pytest.raises(RuntimeError, match="rate limit") as error:
            search("pixabay", "glass")
        assert secret not in str(error.value)
        assert connection.return_value.request.call_count == 2
    finally:
        jobs.close()


def test_pixabay_media_preview_import_and_reuse(tmp_path, monkeypatch):
    import subprocess
    from io import BytesIO
    from unittest.mock import MagicMock

    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace
    from clipflow.picture.overlays import pixabay as pixabay_overlays

    monkeypatch.setenv("PIXABAY_API_KEY", "fixture-private-key")
    variants, clips = {}, {}
    for name, width in (("tiny", 64), ("medium", 160)):
        path = tmp_path / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        f"testsrc2=s={width}x{width // 2}:r=6:d=1", "-c:v", "libx264", str(path)], check=True)
        clips[name] = path.read_bytes()
        # The live API declares slightly more bytes than the CDN serves.
        variants[name] = {"width": width, "height": width // 2, "size": len(clips[name]) + 97,
                          "url": f"https://cdn.pixabay.com/video/{name}.mp4"}
    connection = MagicMock()
    monkeypatch.setattr(pixabay_overlays, "HTTPSConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    requests = []

    def serve(method, url):
        if url.startswith("/api/"):
            response.getheader.return_value = None
            response.read.side_effect = BytesIO(json.dumps({"hits": [{
                "id": 125, "user": "artist", "tags": "glass", "duration": 1, "videos": variants,
            }], "totalHits": 1}).encode()).read
        else:
            requests.append(url)
            response.getheader.return_value = str(len(clips[Path(url).stem]))
            response.read.side_effect = BytesIO(clips[Path(url).stem]).read

    connection.return_value.request.side_effect = serve
    jobs = EditJobs(Workspace(tmp_path))
    try:
        asset = "pixabay:125"
        preview = media_tools.inspect_provider_overlay(jobs.workspace, asset)
        local = media_tools.inspect_overlay(jobs.workspace, "tiny.mp4")
        assert preview["sampled_times"] == local["sampled_times"] and preview["sheets"] == local["sheets"]
        assert requests == ["/video/tiny.mp4"]
        monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
        with pytest.raises(ValueError, match="Available sizes"):
            media_tools.import_provider_overlay(jobs.workspace, asset, "large")
        media_tools.import_provider_overlay(jobs.workspace, asset, "tiny")
        imported = media_tools.import_provider_overlay(jobs.workspace, asset, "medium")
        assert requests == ["/video/tiny.mp4", "/video/medium.mp4"]
        assert imported["path"] == "shared:overlays/pixabay/125-medium/clip.mp4"
        assert imported["display_title"] == "Glass"
        metadata = jobs.workspace.visual_asset(imported["path"]).with_name("source.json")
        assert json.loads(metadata.read_text(encoding="utf-8"))["display_title"] == "Glass"
        assert jobs.workspace.visual_asset(imported["path"]).read_bytes() == clips["medium"]
        connection.reset_mock()
        monkeypatch.delenv("PIXABAY_API_KEY")
        assert media_tools.import_provider_overlay(jobs.workspace, asset, "medium") == imported
        connection.assert_not_called()
    finally:
        jobs.close()


def test_a_second_server_in_the_same_workspace_warns_in_every_status(tmp_path, monkeypatch):
    # 2026-11-22: an older server kept running beside the restarted one, with older code.
    from clipflow.agent import mcp_server
    from clipflow.source.catalog.catalog_cache import catalog_lock

    seen = []
    monkeypatch.setattr(mcp_server, "create_server", lambda jobs: jobs)
    monkeypatch.setattr(mcp_server, "run_stdio", lambda jobs: seen.append(jobs.warning))
    assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert seen == [None]
    with catalog_lock(tmp_path / "output" / "mcp" / "clipflow", "server"):
        assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert "Another ClipFlow MCP server" in seen[1]


def test_sfx_browse_and_hybrid_handoff(tmp_path, monkeypatch):
    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace
    from clipflow.sound.sfx import sound_search
    from tests.helpers.operations_server import create_server

    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(tmp_path / "missing"))
    folder = tmp_path / "sounds"
    folder.mkdir()
    (folder / "click.wav").touch()
    jobs = EditJobs(Workspace(tmp_path))

    def search(local, query, limit, refresh):
        assert (query, limit, refresh) == ("a click", 1, True)
        return {"method": "hybrid", "results": local.candidates()}

    async def check():
        server = create_server(jobs)
        args = {"folders": ["sounds"], "limit": 1}
        result = await server.call_tool("search_sfx", args)
        browse = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert browse["results"][0]["path"] == "sounds/click.wav"
        with pytest.raises(ValueError, match="rank_sfx"):
            await server.call_tool("search_sfx", {"method": "auto"})
        from mcp.server.fastmcp.exceptions import ToolError

        with pytest.raises(ToolError, match="download CLAP"):
            await server.call_tool("rank_sfx", dict(args, query="a click"))
        with pytest.raises(ToolError, match="rank_sfx"):
            await server.call_tool("search_provider_sfx", {"provider": "local", "query": "click"})
        monkeypatch.setattr(sound_search, "search_index", search)
        result = await server.call_tool("rank_sfx", dict(args, query="a click", refresh=True))
        ranked = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert ranked["results"] == browse["results"]
        captured = []

        def filtered(local, query, limit, refresh, tags):
            captured.append(tags)
            return {"method": "hybrid", "results": []}

        monkeypatch.setattr(sound_search, "search_index", filtered)
        await server.call_tool("rank_sfx", dict(args, query="click", tags=["metal", "snap"]))
        assert captured == [["metal", "snap"]]
        with pytest.raises(ToolError, match="non-empty tag"):
            await server.call_tool("rank_sfx", dict(args, query="click", tags=["  "]))

    try:
        anyio.run(check)
    finally:
        jobs.close()


def test_live_notes_reach_an_mcp_agent_and_its_reply_reaches_the_viewer(tmp_path):
    """A viewer note travels over stdio to the agent; its reply is linked to the version it published."""
    import os
    import subprocess

    from clipflow.live import feedback as live_feedback
    from clipflow.live.versions import publish, session_files

    def movie(name):
        path = tmp_path / name
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=1",
                        "-c:v", "libx264", str(path)], check=True)
        return path

    folder = tmp_path / "output/live"
    publish(movie("one.mp4"), folder, why="A test version for the Live replay.")
    old = next(iter(session_files(folder)))
    drawing = dict(frame=6, seconds=6 / 24, marks=[
        dict(tool="pen", points=[[0.2, 0.2], [0.4, 0.2], [0.4, 0.5], [0.2, 0.2]]),
        dict(tool="arrow", color="white", points=[[0.6, 0.5], [0.9, 0.5]])])
    key = live_feedback.add(folder, old, "Hold the last shot longer", 4, 8, 4 / 24, 8 / 24, {}, sketch=drawing)

    def payload(result):
        assert not result.isError, result.content
        return json.loads(result.content[0].text)

    async def check():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-c", "from clipflow.agent.mcp_server import main; main()",
                  "--workspace", str(tmp_path), "--compact"],
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
            cwd=str(PROJECT_ROOT),
        )
        with anyio.fail_after(60), (tmp_path / "server-stderr.log").open("w", encoding="utf-8") as errlog:
            async with stdio_client(parameters, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    ask = dict(action="workflow", options=dict(op="feedback"))
                    listed = await session.call_tool("review_edit", ask)
                    note, = payload(listed)["feedback"]["items"]
                    assert note["sketch"] == dict(frame=6, seconds=0.25, sheet=1, marks=[
                        {"tool": "pen", "color": "#FF4D8D", "box": [0.2, 0.2, 0.4, 0.5]},
                        {"tool": "arrow", "color": "#FFFFFF", "from": [0.6, 0.5], "to": [0.9, 0.5]}])
                    assert [part.type for part in listed.content] == ["text", "text", "image"]
                    assert note["id"] == key and note["text"] == "Hold the last shot longer"
                    publish(movie("two.mp4"), folder, why="A test version for the Live replay.")
                    reply = dict(op="feedback", id=key, version=note["version"], status="addressed",
                                 reply="Held the last shot for 12 more frames.")
                    payload(await session.call_tool("review_edit", dict(action="workflow", options=reply)))
                    assert len((await session.call_tool("review_edit", ask)).content) == 1  # Answered: no picture again.

    anyio.run(check)
    newest = list(session_files(folder))[-1]
    assert live_feedback.answered(folder) == {key: newest}
    note, = live_feedback.notes(folder)
    assert note["status"] == "addressed" and note["reply"].startswith("Held the last shot")
