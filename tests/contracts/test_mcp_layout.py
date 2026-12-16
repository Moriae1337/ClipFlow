"""MCP ownership preserves SDK-visible contracts and process lifecycle."""

import inspect
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.helpers.paths import FIXTURES


def test_mcp_operations_have_canonical_owners_and_supported_exports():
    from clipflow.interfaces import mcp_server
    from clipflow.interfaces.mcp import compact, tools, transport

    assert mcp_server.create_server is compact.create_compact_server
    assert mcp_server.run_stdio is transport.run_stdio
    assert tools.create_server.__module__ == tools.__name__
    assert transport.run_stdio.__module__ == transport.__name__


def test_mcp_imports_do_not_load_optional_sdk_or_media():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.interfaces.mcp_server import create_server, run_stdio, main
from clipflow.interfaces.mcp.prompts import SERVER_INSTRUCTIONS
assert not any(name in sys.modules for name in (
    'mcp', 'anyio', 'cv2', 'librosa', 'clipflow.application.mcp.jobs',
))
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_mcp_sdk_contract_matches_original():
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.prompts import SERVER_INSTRUCTIONS
    from clipflow.interfaces.mcp.tools import create_server
    from clipflow.interfaces.mcp_server import main, run_stdio

    expected = json.loads(
        (FIXTURES / "mcp_refactor_contract.json").read_text(encoding="utf-8")
    )

    async def check():
        server = create_server(object())
        assert SERVER_INSTRUCTIONS == expected["instructions"]
        tools = [
            tool.model_dump(mode="json", by_alias=True)
            for tool in await server.list_tools()
            if tool.name
            not in (
                "get_model_requests",
                "save_audio_dsp",
                "inspect_audio_dsp",
                "apply_audio_dsp",
                "submit_model_responses",
                "start_song_edit",
                "revise_chapter",
                "list_steps",
                "run_step",
                "prepare_source",
                "select_source_audio",
                "review_speakers",
                "look_source",
                "look_shot",
                "inspect_frames",
                "render_time_map",
                "align_dialogue",
                "music_cues",
                "shot_cues",
                "rank_sfx",
                "synthesize_sfx",
                "index_sfx",
                "render_project",
                "review_reel",
                "separate_audio",
                "mix_audio",
                "listen_audio",
                "inspect_audio",
                "audio_effect_catalog",
                "cut_audio_plan",
                "revise_audio_gain",
                "inspect_audio_plan",
                "revise_audio_effect",
                "save_audio_preset",
                "audition_sfx",
                "save_sfx_recipe",
                "list_sfx_recipes",
                "inspect_sfx_recipe",
                "apply_sfx_recipe",
                "list_audio_presets",
                "inspect_audio_preset",
                "apply_audio_preset",
                "get_capabilities",
                "check_model_weights",
                "fetch_model_weights",
                "narration_capabilities",
                "list_elevenlabs_voices",
                "narrate",
                "preview_grade",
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
                "mix_sfx",
                "list_sfx_providers",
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
                "replace_layer_source",
                "inspect_graphics_source",
                "preview_graphics",
                "inspect_blender_scene",
                "edit_blender_scene",
                "open_blender_session",
                "blender_session_step",
                "close_blender_session",
                "render_graphics",
                "rerender_graphics",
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
                "search_openverse_sfx",
                "list_fonts",
                "preview_fonts",
                "measure_text",
                "measure_overlay",
                "preview_overlay",
                "render_overlay",
                "composite_layers",
                "text_preflight",
                "render_typography",
                "look_song",
                "plan_song",
                "find_lines",
                "try_cut",
                "revise_dialogue",
                "check_cut",
                "look_final",
                "apply_cut",
                "start_block_map",
                "prepare_cut_audit",
                "get_cut_audit_request",
                "get_cut_audit_card",
                "submit_cut_audit_response",
                "get_job_status",
                "cancel_job",
                "get_job_scene_card",
                "start_batch",
                "list_batch_jobs",
                "get_batch_status",
                "resume_batch",
                "cancel_batch",
                "get_batch_model_request",
                "get_batch_scene_card",
                "submit_batch_model_response",
                "start_dialogue_review",
                "start_dialogue_story_review",
                "start_dialogue_music_review",
                "start_dialogue_timing_review",
            )
        ]
        # SDK releases may clean docstring indentation; retain all actual wording.
        for tool in [*tools, *expected["tools"]]:
            tool["description"] = inspect.cleandoc(tool["description"])
        edit = next(tool for tool in tools if tool["name"] == "start_edit")
        properties = edit["inputSchema"]["properties"]
        additions = {"dialogue_retrieval", "voice_budget_seconds", "dialogue_keywords",
                     "scene_workers", "description_workers", "block_selection", "music_start"}
        assert additions <= properties.keys()
        assert not additions & set(edit["inputSchema"].get("required", []))
        assert properties["dialogue_retrieval"]["type"] == "boolean"
        assert properties["dialogue_retrieval"]["default"] is False
        assert properties["scene_workers"]["type"] == "integer"
        assert properties["scene_workers"]["default"] == 4
        assert properties["description_workers"]["type"] == "integer"
        assert properties["description_workers"]["default"] == 4
        for field in additions:
            properties.pop(field)
        extension = (
            "dialogue_retrieval=True uses scoped keyword planning and bounded original context.\n"
            "voice_budget_seconds limits total story speech; dialogue_keywords skips query planning.\n"
            "scene_workers controls local scene inspection (1–8); 1 runs sequentially.\n"
            "description_workers bounds simultaneous independent description batches (1–8).\n"
            "Use pending_request_ids from status and fetch each request by its request_id.\n"
            "Dependent editorial stages remain ordered; 1 keeps description calls sequential.\n"
        )
        assert extension in edit["description"]
        edit["description"] = edit["description"].replace(extension, "")
        short = "a short catalog edit (at most 40 s) from"
        assert short in edit["description"]
        edit["description"] = edit["description"].replace(short, "a catalog edit from")
        song = "\nFor an automated catalog job covering a whole song or longer music, use start_song_edit.\n"
        assert song in edit["description"]
        edit["description"] = edit["description"].replace(song, "")
        selection = (
            "\nblock_selection: a ready chapter block selection; only its blocks' shots\n"
            "are described and cut. Not available with dialogue=True yet."
        )
        assert selection in edit["description"]
        edit["description"] = edit["description"].replace(selection, "")
        window = (
            "\nmusic_start: song second where this edit's music begins (e.g. a chapter's\n"
            "music_start); the edit then covers exactly [music_start, music_start + duration]."
        )
        assert window in edit["description"]
        edit["description"] = edit["description"].replace(window, "")
        request = next(tool for tool in tools if tool["name"] == "get_model_request")
        assert request["inputSchema"]["properties"]["request_id"]["default"] is None
        assert "request_id" not in request["inputSchema"]["required"]
        request["inputSchema"]["properties"].pop("request_id")
        assert request["description"] == (
            "Read a pending request with its scene cards; omitted request_id selects the oldest unanswered one."
        )
        request["description"] = next(
            tool["description"] for tool in expected["tools"] if tool["name"] == "get_model_request"
        )
        status = next(tool for tool in tools if tool["name"] == "get_edit_status")
        assert status["description"] == (
            "Read progress, pending request IDs, errors, and outputs; wait at most 20 seconds."
        )
        status["description"] = next(
            tool["description"] for tool in expected["tools"] if tool["name"] == "get_edit_status"
        )
        submit = next(tool for tool in tools if tool["name"] == "submit_model_response")
        assert "fix what the error names and submit again for the same request_id" in submit["description"]
        submit["description"] = next(
            tool["description"] for tool in expected["tools"] if tool["name"] == "submit_model_response"
        )
        assert {
            "name": server.name,
            "instructions": server.instructions,
            "tools": tools,
            "signatures": {f.__name__: str(inspect.signature(f)) for f in (create_server, run_stdio, main)},
        } == expected

    anyio.run(check)


def test_all_registered_tools_forward_to_the_same_job_operations():
    pytest.importorskip("mcp")
    import anyio

    from clipflow.contracts.media import SceneCard
    from clipflow.interfaces.mcp.tools import create_server
    from clipflow.planning.defaults import DEFAULT_TARGET_THEME

    calls = []

    class Jobs:
        def __getattr__(self, name):
            def call(*args, **kwargs):
                calls.append((name, args, kwargs))
                if name == "request":  # get_model_request reads its id and cards back
                    return {"operation": name, "request_id": "request", "scene_cards": []}
                return SceneCard(3, b"offline jpeg", "image/jpeg") if name == "card" else {"operation": name}

            return call

    async def check():
        server = create_server(Jobs())
        await server.call_tool("start_edit", {"videos": ["video.mp4"], "audio": "music.mp3"})
        await server.call_tool("get_edit_status", {"job_id": "job", "wait_seconds": 0.5})
        await server.call_tool("get_model_request", {"job_id": "job"})
        await server.call_tool("get_scene_card", {"job_id": "job", "request_id": "request", "scene_id": 3})
        await server.call_tool(
            "submit_model_response", {"job_id": "job", "request_id": "request", "response": "{}"}
        )
        for tool in ("cancel_edit", "render_edit", "inspect_edit"):
            await server.call_tool(tool, {"job_id": "job"})

    anyio.run(check)
    assert calls == [
        (
            "start_edit",
            (["video.mp4"], "music.mp3"),
            {
                "brief": DEFAULT_TARGET_THEME,
                "duration": 40,
                "model": None,
                "catalog_path": None,
                "music_interpretation_path": None,
                "max_model_requests": None,
                "dialogue": False,
                "transcript_path": None,
                "scene_workers": 4,
                "description_workers": 4,
            },
        ),
        ("status", ("job", 0.5), {}),
        ("request", ("job",), {}),
        ("card", ("job", "request", 3), {}),
        ("submit", ("job", "request", "{}"), {}),
        ("cancel", ("job",), {}),
        ("render", ("job",), {}),
        ("inspect", ("job",), {}),
    ]


@pytest.mark.parametrize("failure_stage", [None, "create", "transport"])
def test_main_closes_jobs_after_success_or_server_failure(monkeypatch, failure_stage):
    pytest.importorskip("mcp")
    from clipflow.application.mcp import jobs, workspace
    from clipflow.interfaces import mcp_server

    events = []
    stub = SimpleNamespace(cache_path=lambda *parts: FIXTURES / "absent-sfx-index")
    monkeypatch.setattr(workspace, "Workspace", lambda path: events.append("workspace") or stub)
    monkeypatch.setattr(
        jobs,
        "EditJobs",
        lambda scope: events.append("jobs") or SimpleNamespace(close=lambda: events.append("close")),
    )

    def create(manager):
        events.append("create")
        if failure_stage == "create":
            raise RuntimeError("offline failure")
        return object()

    def run(server):
        events.append("transport")
        if failure_stage == "transport":
            raise RuntimeError("offline failure")

    monkeypatch.setattr(mcp_server, "create_server", create)
    monkeypatch.setattr(mcp_server, "run_stdio", run)
    if failure_stage:
        with pytest.raises(RuntimeError, match="offline failure"):
            mcp_server.main(["--workspace", "offline"])
    else:
        assert mcp_server.main(["--workspace", "offline"]) == 0
    assert events == [
        "workspace",
        "jobs",
        "create",
        *([] if failure_stage == "create" else ["transport"]),
        "close",
    ]
