"""Official MCP clients can drive edits and receive native image content."""

import base64
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="Protocol checks require the optional MCP extra")

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_tool_contracts_expose_only_scoped_edit_operations(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    async def check():
        jobs = EditJobs(Workspace(tmp_path))
        try:
            server = create_server(jobs)
            tools = {tool.name: tool for tool in await server.list_tools()}
            assert set(tools) == {"start_edit", "start_song_edit", "revise_chapter", "list_steps", "run_step", "prepare_source", "look_source", "look_shot", "look_song", "plan_song", "find_lines", "try_cut", "check_cut", "look_final", "apply_cut", "start_block_map", "get_edit_status", "get_model_request", "get_model_requests",
                                  "list_sfx_providers", "search_provider_sfx", "search_sfx", "search_openverse_sfx", "list_fonts", "preview_fonts", "measure_text", "measure_overlay", "preview_overlay", "render_overlay", "inspect_frames", "get_scene_card", "submit_model_response", "submit_model_responses", "cancel_edit", "render_edit", "inspect_edit", "import_edit_to_ae",
                                  "prepare_cut_audit", "get_cut_audit_request", "get_cut_audit_card", "submit_cut_audit_response", "start_batch", "list_batch_jobs", "get_batch_status", "resume_batch", "cancel_batch", "get_batch_model_request", "get_batch_scene_card", "submit_batch_model_response"}
            assert tools["get_scene_card"].annotations.readOnlyHint is True
            assert tools["inspect_frames"].annotations.readOnlyHint is True
            assert tools["list_sfx_providers"].annotations.openWorldHint is False
            search = tools["search_provider_sfx"]
            assert search.annotations.openWorldHint is True
            assert set(search.inputSchema["properties"]) == {"provider", "query", "page", "limit"}
            assert tools["search_sfx"].annotations.openWorldHint is False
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
    fixture = Path(__file__).with_name("mcp_fixture_server.py")

    def payload(result):
        assert not result.isError, result.content
        return json.loads(result.content[0].text)

    async def check():
        import os
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(fixture), str(tmp_path)],
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        with anyio.fail_after(20), (tmp_path / "server-stderr.log").open("w", encoding="utf-8") as errlog:
            async with stdio_client(parameters, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    assert len((await session.list_tools()).tools) == 49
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
