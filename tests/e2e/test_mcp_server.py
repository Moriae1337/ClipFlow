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
    "animate_cut",
    "check_animation",
    "review_animation",
    "export_animation",
    "import_animation",
    "build_ae_project",
    "build_capcut_draft",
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
    "add_overlay", "update_layer", "inspect_composition", "preview_composition",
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
    "render_typography",
    "resume_batch",
    "revise_chapter",
    "revise_dialogue",
    "run_step",
    "search_openverse_sfx",
    "search_provider_sfx",
    "search_sfx",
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


EXPECTED_TOOLS = LEGACY_WITHOUT_DOCS | {"rank_sfx", "review_reel", "fetch_model_weights"}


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
    assert report["features"]["interpolation"] == {
        "missing_modules": ["torch"],
        "weights": {"rife": "present", "film": "missing"},
    }


def test_tool_contracts_expose_only_scoped_edit_operations(tmp_path):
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
            assert tools["search_openverse_sfx"].annotations.openWorldHint is True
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
