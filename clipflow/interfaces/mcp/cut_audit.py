"""Workspace-scoped access to prepared final-cut audit evidence."""

import base64
from pathlib import Path


def register_cut_audit_tools(server, workspace):
    from mcp.types import ImageContent, ToolAnnotations

    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    def directory(value):
        if workspace is None:
            raise ValueError("No configured audit workspace")
        path = Path(value)
        return workspace.contained(path if path.is_absolute() else workspace.root / path)

    def scoped_audit(value):
        from clipflow.application.editing.cut_audit import _read_json

        path = directory(value)
        for name in (
            "evidence.json",
            "request.json",
            "report.json",
            "response.json",
            "review.html",
            "audit.review.lock",
        ):
            directory(path / name)
        manifest = _read_json(path / "evidence.json")
        directory(manifest["cut_dir"])
        for source in manifest["files"]:
            directory(source)
        return path

    @server.tool(annotations=write, structured_output=False)
    def prepare_cut_audit(cut_dir: str) -> dict:
        """Export actual trim/cut image evidence for a completed workspace library cut.

        No model calls. Returns audit_dir for get_cut_audit_request, get_cut_audit_card
        and submit_cut_audit_response. At most 32 clips; source plan is unchanged.
        """
        from uuid import uuid4

        from clipflow.application.editing.cut_audit import _read_json
        from clipflow.application.editing.cut_audit import prepare_cut_audit as prepare
        from clipflow.contracts.plan import EditPlan

        source = directory(cut_dir)
        directory(source / "plan.json")
        directory(source / "report.json")
        plan = EditPlan.model_validate(_read_json(source / "plan.json"))
        for clip in plan.clips:
            workspace.video(clip.asset_path, allow_generated=True)
        workspace.audio(plan.music_path)
        # create_run reserves a unique contained parent; audit creates its own fresh child.
        output = workspace.create_run("audit_" + uuid4().hex) / "audit"
        return prepare(source, output)

    @server.tool(annotations=read, structured_output=False)
    def get_cut_audit_request(audit_dir: str) -> dict:
        """Read the source-bound visual-audit prompt/schema and all evidence card IDs."""
        from clipflow.application.editing.cut_audit import get_cut_audit_request as request

        return request(scoped_audit(audit_dir))

    @server.tool(annotations=read, structured_output=False)
    def get_cut_audit_card(audit_dir: str, card_id: int):
        """View one verified actual-trim or transition JPEG; inspect every card before answering."""
        from clipflow.application.editing.cut_audit import get_cut_audit_card as card

        evidence = card(scoped_audit(audit_dir), card_id)
        return [
            ImageContent(
                type="image",
                data=base64.b64encode(evidence.image_bytes).decode("ascii"),
                mimeType=evidence.mime_type,
            )
        ]

    @server.tool(annotations=write, structured_output=False)
    def submit_cut_audit_response(audit_dir: str, response: str) -> dict:
        """Apply complete audit JSON after inspecting all cards. Uncertain needs human review.

        Does not alter the edit or claim speech/continuous-motion review. A different
        second response is rejected; replaying the same response is idempotent.
        """
        from clipflow.application.editing.cut_audit import review_cut_audit

        return review_cut_audit(scoped_audit(audit_dir), response=response)
