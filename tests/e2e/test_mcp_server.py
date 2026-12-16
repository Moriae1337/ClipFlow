"""Official MCP clients can drive edits and receive native image content."""

import base64
import json
import sys
from pathlib import Path

import pytest

from tests.helpers.paths import PROJECT_ROOT, TESTS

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
    "export_animation",
    "import_animation",
    "build_ae_project",
    "build_capcut_draft",
    "save_effect_program",
    "save_effect_preset",
    "apply_effect_preset",
    "create_animation",
    "inspect_animation",
    "revise_animation",
    "preview_animation",
    "render_animation",
    "package_animation",
    "bake_animation_prefix",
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
    "list_fonts",
    "list_sfx_providers",
    "list_steps",
    "look_final",
    "look_shot",
    "look_song",
    "look_source",
    "measure_overlay",
    "measure_text",
    "mix_sfx",
    "plan_song",
    "prepare_cut_audit",
    "prepare_source",
    "preview_fonts",
    "preview_grade",
    "preview_overlay",
    "render_edit",
    "render_overlay",
    "render_typography",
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
    "export_composition",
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
    "text_preflight",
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
    "save_audio_preset", "list_audio_presets", "inspect_audio_preset", "apply_audio_preset",
    "select_source_audio",
    "review_speakers",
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

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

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


def _check_tool_docs(tools):
    """Check published examples without invoking potentially mutating operations."""
    from jsonschema import Draft202012Validator

    for name, tool in tools.items():
        meta = tool.meta or {}
        if name in LEGACY_WITHOUT_DOCS and not any(key.startswith("clipflow/") for key in meta):
            continue
        assert (tool.description or "").strip(), f"{name}: add a tool description"
        category = meta.get("clipflow/category")
        assert isinstance(category, str) and category.strip(), f"{name}: add clipflow/category"

        links = meta.get("clipflow/related", [])
        assert isinstance(links, list), f"{name}: clipflow/related must be a list"
        for link in links:
            assert isinstance(link, str) and link in tools, f"{name}: unknown related tool {link!r}"
            assert link != name, f"{name}: remove the self link"
        assert len(links) == len(set(links)), f"{name}: duplicate related tool"

        examples = meta.get("clipflow/examples", [])
        assert isinstance(examples, list), f"{name}: clipflow/examples must be a list"
        schema = tool.inputSchema
        for index, args in enumerate(examples):
            label = f"{name} clipflow/examples[{index}]"
            assert isinstance(args, dict), f"{label}: expected an argument object"
            if "properties" in schema and "additionalProperties" not in schema and "patternProperties" not in schema:
                unknown = args.keys() - schema["properties"].keys()
                assert not unknown, f"{label}: unknown arguments {sorted(unknown)}"
            error = next(Draft202012Validator(schema).iter_errors(args), None)
            if error:
                pytest.fail(f"{label} {error.json_path}: {error.message}")


def test_model_download_needs_client_confirmation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mcp.server.fastmcp import Context

    from clipflow.application import model_setup
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    downloads = []
    approvals = iter([False, True])

    async def confirm(self, message, schema):
        return SimpleNamespace(action="accept", data=schema(approve=next(approvals)))

    def prepare(profile, *, fetch, workspace):
        if fetch:
            downloads.append(profile)
        return {"status": "present" if downloads else "missing"}

    monkeypatch.setattr(Context, "elicit", confirm)
    monkeypatch.setattr(model_setup, "prepare_model", prepare)

    async def check():
        server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

        async def fetch():
            result = await server.call_tool("fetch_model_weights", {"profile": "rife"})
            return json.loads(result[0].text)["status"]

        assert await fetch() == "cancelled"
        assert not downloads
        assert await fetch() == "present"
        assert await fetch() == "present"
        assert downloads == ["rife"]

    anyio.run(check)


def test_capabilities_distinguish_packages_from_weights(tmp_path, monkeypatch):
    from clipflow.application.mcp import capabilities
    from clipflow.application.mcp.workspace import Workspace

    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    monkeypatch.setattr(capabilities, "find_spec", lambda name: None if name == "torch" else object())
    (tmp_path / "rife46.bin").write_bytes(b"fixture")
    report = capabilities.get_capabilities(Workspace(tmp_path))
    assert report["cuda"] is None
    graphics = report["features"]["graphics_sources"]
    assert graphics["operation"] == "inspect_graphics_source"
    assert "lookup" not in graphics
    assert graphics["nested_layers"] is True
    assert graphics["media_hash_verified"] and graphics["dependency_checks"] == "existence"
    assert not graphics["executes_scripts"] and not graphics["render_supported"]
    replacement = report["features"]["editable_sources"]
    assert replacement["operation"] == "replace_layer_source"
    assert "targets" not in replacement and "sources" not in replacement
    assert not replacement["renders_media"] and not replacement["archives_media"]
    assert replacement["alpha_loss_checked"] is True
    assert replacement["alpha_sampling"]["override_default"] is False
    assert report["features"]["interpolation"] == {
        "missing_modules": ["torch"],
        "weights": {"rife": "present", "film": "missing"},
    }


def test_hyperframes_capabilities_do_not_launch_programs(tmp_path, monkeypatch):
    from clipflow.application.mcp.capabilities import get_capabilities
    from clipflow.application.mcp.workspace import Workspace

    ws = Workspace(tmp_path)
    monkeypatch.delenv("CLIPFLOW_NODE_EXE", raising=False)
    monkeypatch.delenv("CLIPFLOW_HYPERFRAMES_CLI", raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: pytest.fail("Unexpected process"))
    features = get_capabilities(ws)["features"]
    missing = features["hyperframes"]
    assert not missing["configured"] and "CLIPFLOW_NODE_EXE" in missing["reason"]
    assert features["graphics_sources"]["operation"] == "inspect_graphics_source"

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

    from clipflow.application.mcp import pixabay_overlays
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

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
        search = jobs.search_provider_overlays
        monkeypatch.delenv("PIXABAY_API_KEY", raising=False)
        with pytest.raises(ValueError, match="PIXABAY_API_KEY"):
            search("pixabay", "glass")
        secret = "fixture-private-key"
        monkeypatch.setenv("PIXABAY_API_KEY", secret)
        with pytest.raises(ValueError):
            search("pixabay", r"C:\clips\glass.mp4")
        with pytest.raises(ValueError):
            jobs.search_overlays("glass", None, 1, 5, ["pixabay"])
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

    from clipflow.application.mcp import pixabay_overlays
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    monkeypatch.setenv("PIXABAY_API_KEY", "fixture-private-key")
    variants, clips = {}, {}
    for name, width in (("tiny", 64), ("medium", 160)):
        path = tmp_path / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        f"testsrc2=s={width}x{width // 2}:r=6:d=1", "-c:v", "libx264", str(path)], check=True)
        clips[name] = path.read_bytes()
        variants[name] = {"width": width, "height": width // 2, "size": len(clips[name]),
                          "url": f"https://cdn.pixabay.com/video/{name}.mp4"}
    connection = MagicMock()
    monkeypatch.setattr(pixabay_overlays, "HTTPSConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    requests = []

    def serve(method, url):
        if url.startswith("/api/"):
            response.read.side_effect = BytesIO(json.dumps({"hits": [{
                "id": 125, "user": "artist", "tags": "glass", "duration": 1, "videos": variants,
            }], "totalHits": 1}).encode()).read
        else:
            requests.append(url)
            response.read.side_effect = BytesIO(clips[Path(url).stem]).read

    connection.return_value.request.side_effect = serve
    jobs = EditJobs(Workspace(tmp_path))
    try:
        asset = "pixabay:125"
        preview = jobs.inspect_provider_overlay(asset)
        local = jobs.inspect_overlay("tiny.mp4")
        assert preview["sampled_times"] == local["sampled_times"] and preview["sheets"] == local["sheets"]
        assert requests == ["/video/tiny.mp4"]
        with pytest.raises(ValueError, match="Available sizes"):
            jobs.import_provider_overlay(asset, "large")
        jobs.import_provider_overlay(asset, "tiny")
        imported = jobs.import_provider_overlay(asset, "medium")
        assert requests == ["/video/tiny.mp4", "/video/medium.mp4"]
        assert (tmp_path / imported["path"]).read_bytes() == clips["medium"]
        connection.reset_mock()
        monkeypatch.delenv("PIXABAY_API_KEY")
        assert jobs.import_provider_overlay(asset, "medium") == imported
        connection.assert_not_called()
    finally:
        jobs.close()


def test_tool_contracts_expose_only_scoped_edit_operations(tmp_path):
    from clipflow.application.mcp.capabilities import get_capabilities
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    async def check():
        jobs = EditJobs(Workspace(tmp_path))
        try:
            server = create_server(jobs)
            tools = {tool.name: tool for tool in await server.list_tools()}
            _check_tool_docs(tools)
            assert set(tools) == EXPECTED_TOOLS
            assert tools["get_capabilities"].annotations.readOnlyHint is True
            features = get_capabilities(jobs.workspace)["features"]
            online = features["online_overlay_search"]
            layers = features["overlay_layers"]

            assert online["operation"] == "search_overlays"
            assert online["provider"] == "pixabay"
            assert online["pixabay"]["operations"] == [
                "inspect_overlay", "import_overlay",
            ]

            assert layers["mask_review"]["overview"] == "inspect_mask"
            assert set(layers["mask_operations"]) <= tools.keys()
            assert "inspect_mask_sequence" not in layers["mask_operations"]

            assert tools["check_model_weights"].annotations.readOnlyHint is True
            assert tools["fetch_model_weights"].annotations.openWorldHint is True
            assert tools["fetch_model_weights"].annotations.readOnlyHint is False
            assert tools["narration_capabilities"].annotations.openWorldHint is False
            assert all(tools[name].annotations.openWorldHint for name in ("narrate", "list_elevenlabs_voices"))
            song_fields = tools["start_song_edit"].inputSchema["properties"]
            assert {"model", "video", "audio", "brief"} <= song_fields.keys()
            assert {"vision_provider", "model_scope", "local_url", "local_model"}.isdisjoint(song_fields)
            assert tools["get_scene_card"].annotations.readOnlyHint is True
            assert tools["inspect_frames"].annotations.readOnlyHint is True
            assert tools["preview_grade"].annotations.readOnlyHint is False
            grade = tools["preview_grade"].inputSchema
            assert set(grade["required"]) == {"video", "start", "end"}
            assert {"gradient", "mix", "curves"} <= grade["properties"].keys()
            assert {"selective", "luma_mask", "color_mask", "bloom", "glow", "grain", "vignette"} <= grade["properties"].keys()
            for name, default in (("exposure", 0.0), ("contrast", 1.0), ("saturation", 1.0)):
                assert grade["properties"][name]["default"] == default
            assert tools["analyze_color"].annotations.readOnlyHint is True
            assert set(tools["analyze_color"].inputSchema["required"]) == {"video", "timestamps"}
            assert tools["analyze_color"].inputSchema["properties"]["colors"]["default"] == 5
            assert tools["mix_sfx"].annotations.readOnlyHint is False
            assert set(tools["mix_sfx"].inputSchema["required"]) == {"video", "cues"}
            assert tools["list_sfx_providers"].annotations.openWorldHint is False
            search = tools["search_provider_sfx"]
            assert search.annotations.openWorldHint is True
            assert set(search.inputSchema["properties"]) == {"provider", "query", "page", "limit"}
            assert tools["search_sfx"].annotations.openWorldHint is False
            assert set(tools["search_sfx"].inputSchema["properties"]) == {"folders", "page", "limit"}
            assert set(tools["rank_sfx"].inputSchema["properties"]) == {
                "query",
                "folders",
                "limit",
                "refresh",
                "tags",
            }
            assert "stop" in tools["index_sfx"].inputSchema["properties"]["action"]["enum"]
            assert set(tools["audition_sfx"].inputSchema["required"]) == {"base", "start", "end", "at", "variants"}
            for identity in ("list_sfx_recipes", "inspect_sfx_recipe"):
                assert tools[identity].annotations.readOnlyHint is True
            for identity in ("audition_sfx", "save_sfx_recipe", "apply_sfx_recipe"):
                assert tools[identity].annotations.readOnlyHint is False
                assert tools[identity].annotations.destructiveHint is False
            assert set(tools["index_sfx"].inputSchema["properties"]) == {"folders", "action"}
            assert tools["index_sfx"].annotations.openWorldHint is False
            with pytest.raises(ValueError, match="always uses hybrid"):
                await server.call_tool("rank_sfx", {"method": "legacy", "query": "tap"})
            with pytest.raises(ValueError, match="only browses"):
                await server.call_tool("search_sfx", {"query": "tap"})
            assert tools["search_overlays"].annotations.openWorldHint is True
            assert tools["search_provider_overlays"].annotations.openWorldHint is True
            for name in ("inspect_provider_overlay", "import_provider_overlay"):
                assert tools[name].annotations.openWorldHint and not tools[name].annotations.readOnlyHint
            assert tools["inspect_overlay"].annotations.readOnlyHint is False
            assert tools["inspect_overlay"].annotations.openWorldHint is True
            assert tools["import_overlay"].annotations.readOnlyHint is False
            assert tools["import_overlay"].annotations.openWorldHint is True
            first = tools["render_graphics"]
            assert first.annotations.openWorldHint and not first.annotations.readOnlyHint
            assert set(first.inputSchema["required"]) == {
                "scene", "source_id", "width", "height", "fps_num", "duration_frames",
            }
            fields = first.inputSchema["properties"]
            assert {"trusted", "node", "cli", "revision", "approved_fingerprint"}.isdisjoint(fields)
            assert fields["fps_den"]["default"] == 1 and fields["profile"]["default"] == "lossless"
            rerender = tools["rerender_graphics"]
            assert rerender.annotations.openWorldHint and not rerender.annotations.readOnlyHint
            assert set(rerender.inputSchema["properties"]) == {
                "media", "composition", "plan", "layer_id", "parameters", "profile", "use_cache",
            }
            assert rerender.inputSchema["required"] == ["parameters"]
            assert rerender.inputSchema["properties"]["profile"]["default"] == "lossless"
            graphics = tools["inspect_graphics_source"]
            assert graphics.annotations.readOnlyHint is True
            assert graphics.annotations.openWorldHint is False
            assert not graphics.inputSchema.get("required")
            assert set(graphics.inputSchema["properties"]) == {"media", "composition", "plan", "layer_id"}
            replace = tools["replace_layer_source"]
            assert replace.annotations.readOnlyHint is False
            assert replace.annotations.destructiveHint is False
            assert replace.annotations.openWorldHint is False
            assert set(replace.inputSchema["required"]) == {"layer_id", "source"}
            fields = replace.inputSchema["properties"]
            assert set(fields) == {"layer_id", "source", "composition", "plan", "allow_alpha_loss"}
            assert fields["allow_alpha_loss"]["default"] is False
            assert fields["allow_alpha_loss"]["type"] == "boolean"
            for operation in ("add_overlay", "update_layer"):
                controls = set(tools[operation].inputSchema["properties"])
                assert {"include_mask", "exclude_mask", "despill", "mask_space", "blend_strength"} <= controls
                assert {"mask", "track_matte", "matte_only", "source_end_seconds", "loop", "reverse", "speed"} <= controls
            assert tools["search_openverse_sfx"].annotations.openWorldHint is True
            assert tools["list_fonts"].annotations.readOnlyHint is True
            assert tools["preview_fonts"].annotations.readOnlyHint is True
            assert set(tools["preview_fonts"].inputSchema["required"]) == {"text", "fonts"}
            measure = tools["measure_text"]
            assert measure.annotations.readOnlyHint is True
            assert set(measure.inputSchema["required"]) == {"text", "font", "font_size"}
            assert measure.inputSchema["properties"]["spacing"]["default"] == 0
            assert measure.inputSchema["properties"]["outline"]["default"] == 0
            animated = tools["measure_overlay"]
            assert animated.annotations.readOnlyHint is True
            assert set(animated.inputSchema["required"]) == {"overlay", "timestamps", "width", "height"}
            assert tools["preview_overlay"].annotations.readOnlyHint is False
            assert tools["preview_overlay"].inputSchema["properties"]["height"]["default"] == 540
            composite = tools["composite_layers"]
            assert composite.annotations.readOnlyHint is False
            assert composite.annotations.destructiveHint is False
            assert set(composite.inputSchema["required"]) == {"video", "layers"}
            assert tools["render_overlay"].annotations.readOnlyHint is False
            assert tools["render_overlay"].annotations.destructiveHint is False
            assert set(tools["render_overlay"].inputSchema["required"]) == {"video", "overlay"}
            assert set(tools["look_song"].inputSchema["properties"]) == {"audio", "start", "end"}
            assert tools["get_model_requests"].annotations.readOnlyHint is True
            assert tools["submit_model_responses"].annotations.readOnlyHint is False
            assert tools["start_edit"].annotations.readOnlyHint is False
            assert tools["get_edit_status"].inputSchema["properties"]["wait_seconds"]["default"] == 0
            assert "api_key" not in tools["start_edit"].inputSchema["properties"]
            assert tools["start_edit"].inputSchema["properties"]["scene_workers"]["default"] == 4
            assert tools["start_edit"].inputSchema["properties"]["description_workers"]["default"] == 4
            assert "request_id" not in tools["get_model_request"].inputSchema["required"]
        finally:
            jobs.close()

    anyio.run(check)


def test_stdio_client_can_answer_request_despite_native_stdout_chatter(tmp_path):
    (tmp_path / "source.mp4").touch()
    (tmp_path / "music.wav").touch()
    fixture = TESTS / "helpers" / "mcp_fixture_server.py"

    def payload(result):
        assert not result.isError, result.content
        return json.loads(result.content[0].text)

    async def check():
        import os
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(fixture), str(tmp_path)],
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
            cwd=str(PROJECT_ROOT),
        )
        with anyio.fail_after(20), (tmp_path / "server-stderr.log").open("w", encoding="utf-8") as errlog:
            async with stdio_client(parameters, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    names = [tool.name for tool in (await session.list_tools()).tools]
                    assert sorted(names) == sorted(EXPECTED_TOOLS)
                    pack = tmp_path / "overlays" / "Particles"
                    pack.mkdir(parents=True)
                    for name in ("Red.MOV", "Red.png", "Red.wav", "Blue.png"):
                        (pack / name).touch()
                    args = {"query": "RED particles", "limit": 1}
                    first = payload(await session.call_tool("search_overlays", args))
                    assert payload(await session.call_tool("search_overlays", {**args, "providers": ["local"]})) == first
                    assert first["results"][0]["path"] == "overlays/Particles/Red.MOV"
                    args["page"] = first["next_page"]
                    second = payload(await session.call_tool("search_overlays", args))
                    assert second["results"][0]["kind"] == "image"
                    assert second["next_page"] is None
                    from PIL import Image

                    Image.new("RGBA", (16, 8), (255, 0, 0, 100)).save(pack / "Red.png")
                    preview = await session.call_tool("inspect_overlay", {"path": second["results"][0]["path"]})
                    assert json.loads(preview.content[0].text)["sampled_transparency"] is True
                    assert preview.content[-1].mimeType == "image/jpeg"
                    selected = {"asset_id": second["results"][0]["asset_id"]}
                    by_id = await session.call_tool("inspect_overlay", selected)
                    assert by_id.content[-1].data == preview.content[-1].data
                    before = set(tmp_path.rglob("*.*"))
                    imported = payload(await session.call_tool("import_overlay", selected))
                    assert imported["path"] == second["results"][0]["path"]
                    assert imported["license"] is None
                    assert payload(await session.call_tool("import_overlay", selected)) == imported
                    assert set(tmp_path.rglob("*.*")) - before == {tmp_path / imported["metadata_path"]}
                    for invalid in ("unknown:clip", "local:../outside.png"):
                        assert (await session.call_tool("import_overlay", {"asset_id": invalid})).isError
                    started = payload(await session.call_tool("start_edit", {"videos": ["source.mp4"], "audio": "music.wav"}))
                    job_id = started["job_id"]
                    for _ in range(100):
                        status = payload(await session.call_tool("get_edit_status", {"job_id": job_id, "wait_seconds": 0.1}))
                        if status["state"] == "awaiting_model":
                            break
                    assert status["state"] == "awaiting_model"
                    request = payload(await session.call_tool("get_model_request", {"job_id": job_id}))
                    arguments = {"job_id": job_id, "request_id": request["request_id"]}
                    card = await session.call_tool("get_scene_card", {**arguments, "scene_id": 3})
                    assert not card.isError
                    assert card.content[0].type == "image"
                    assert card.content[0].mimeType == "image/jpeg"
                    assert base64.b64decode(card.content[0].data)[:2] == bytes([0xFF, 0xD8])
                    invalid = await session.call_tool("submit_model_response", {**arguments, "response": "{}"})
                    assert invalid.isError
                    payload(await session.call_tool("submit_model_response", {**arguments, "response": '{"scene":3}'}))
                    for _ in range(100):
                        status = payload(await session.call_tool("get_edit_status", {"job_id": job_id, "wait_seconds": 0.1}))
                        if not status["active"]:
                            break
                    assert status["state"] == "completed"
                    assert Path(status["outputs"]["plan"]).read_text() == "finished"
                    second = payload(await session.call_tool("start_edit", {"videos": ["source.mp4"], "audio": "music.wav"}))
                    payload(await session.call_tool("cancel_edit", {"job_id": second["job_id"]}))

    anyio.run(check)


def test_a_second_server_in_the_same_workspace_warns_in_every_status(tmp_path, monkeypatch):
    # 2026-11-22: an older server kept running beside the restarted one, with older code.
    from clipflow.catalog.cache import catalog_lock
    from clipflow.interfaces import mcp_server

    seen = []
    monkeypatch.setattr(mcp_server, "create_server", lambda jobs: jobs)
    monkeypatch.setattr(mcp_server, "run_stdio", lambda jobs: seen.append(jobs.warning))
    assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert seen == [None]
    with catalog_lock(tmp_path / "output" / "mcp" / "clipflow", "server"):
        assert mcp_server.main(["--workspace", str(tmp_path)]) == 0
    assert "Another ClipFlow MCP server" in seen[1]


def test_sfx_browse_and_hybrid_handoff(tmp_path, monkeypatch):
    from clipflow.application.editing import sound_search
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    monkeypatch.delenv("CLIPFLOW_SFX_CONFIG", raising=False)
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

        with pytest.raises(ToolError, match="models check clap"):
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
