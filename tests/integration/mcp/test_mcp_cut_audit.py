"""MCP audit tools expose verified images and reject workspace escapes."""

import json

import pytest

pytest.importorskip("mcp")
import anyio

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.tools import create_server
from tests.integration.editing.test_cut_audit import answer
from tests.integration.editing.test_cut_audit import cut as cut
from tests.e2e.test_library_first_cut import library as library


def test_mcp_audit_tools_are_registered_and_scoped(cut):
    root, directory = cut

    async def check():
        jobs = EditJobs(Workspace(root))
        try:
            server = create_server(jobs)
            tools = {t.name: t for t in await server.list_tools()}
            assert {
                "prepare_cut_audit",
                "get_cut_audit_request",
                "get_cut_audit_card",
                "submit_cut_audit_response",
            } <= tools.keys()
            assert tools["get_cut_audit_card"].annotations.readOnlyHint
            assert not tools["prepare_cut_audit"].annotations.readOnlyHint
            # FastMCP's internal tool manager returns the original Python functions.
            prepare = server._tool_manager.get_tool("prepare_cut_audit").fn
            request = server._tool_manager.get_tool("get_cut_audit_request").fn
            card = server._tool_manager.get_tool("get_cut_audit_card").fn
            submit = server._tool_manager.get_tool("submit_cut_audit_response").fn
            result = prepare(str(directory))
            data = request(result["output"])
            assert len(data["scene_cards"]) == 3
            assert card(result["output"], 2)[0].type == "image"
            assert submit(result["output"], answer(data))["overall_verdict"] == "supported"
            with pytest.raises(ValueError):
                request(str(root / ".." / "outside"))
            manifest_path = __import__("pathlib").Path(result["output"]) / "evidence.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"]["/etc/passwd"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest))
            with pytest.raises(ValueError, match="workspace"):
                request(result["output"])
        finally:
            jobs.close()

    anyio.run(check)


@pytest.mark.parametrize("name", ["review.html", "audit.review.lock"])
def test_mcp_rejects_output_symlinks_outside_workspace(cut, name):
    from pathlib import Path

    root, directory = cut
    sentinel = root.parent / f"{root.name}-{name}-outside"
    sentinel.write_text("untouched")
    jobs = EditJobs(Workspace(root))
    try:
        server = create_server(jobs)
        prepare = server._tool_manager.get_tool("prepare_cut_audit").fn
        request = server._tool_manager.get_tool("get_cut_audit_request").fn
        submit = server._tool_manager.get_tool("submit_cut_audit_response").fn
        result = prepare(str(directory))
        data = request(result["output"])
        target = Path(result["output"]) / name
        target.unlink(missing_ok=True)
        target.symlink_to(sentinel)
        with pytest.raises(ValueError, match="workspace"):
            submit(result["output"], answer(data))
        assert sentinel.read_text() == "untouched"
    finally:
        jobs.close()
