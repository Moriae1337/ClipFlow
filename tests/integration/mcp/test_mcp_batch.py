"""The connected batch workflow is additive and persists beyond an MCP registry."""

import pytest

pytest.importorskip("mcp")
import anyio

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.tools import create_server
from tests.e2e.test_batch_jobs import batch_media as batch_media
from tests.e2e.test_batch_jobs import library as library
from tests.e2e.test_batch_jobs import wait_state

NAMES = {
    "start_batch",
    "list_batch_jobs",
    "get_batch_status",
    "resume_batch",
    "cancel_batch",
    "get_batch_model_request",
    "get_batch_scene_card",
    "submit_batch_model_response",
}


def test_mcp_registers_workspace_scoped_batch_control_and_native_images(batch_media):
    root, folder, audio = batch_media
    jobs = EditJobs(Workspace(root))

    async def check():
        server = create_server(jobs)
        tools = {t.name: t for t in await server.list_tools()}
        assert NAMES <= tools.keys()
        assert tools["get_batch_status"].annotations.readOnlyHint
        assert not tools["start_batch"].annotations.readOnlyHint
        start = server._tool_manager.get_tool("start_batch").fn
        request = server._tool_manager.get_tool("get_batch_model_request").fn
        card = server._tool_manager.get_tool("get_batch_scene_card").fn
        cancel = server._tool_manager.get_tool("cancel_batch").fn
        result = start(
            str(folder), str(audio), queries=["color"], duration=2, workers=2, window_seconds=1, render=False
        )
        await anyio.to_thread.run_sync(lambda: wait_state(jobs.batches, result["job_id"], {"awaiting_model"}))
        pending = request(result["job_id"])
        assert card(result["job_id"], pending["request_id"], 0)[0].type == "image"
        cancel(result["job_id"])
        await anyio.to_thread.run_sync(lambda: wait_state(jobs.batches, result["job_id"], {"cancelled"}))
        with pytest.raises(ValueError):
            start(str(root.parent), str(audio), queries=["color"])

    try:
        anyio.run(check)
    finally:
        jobs.close()
