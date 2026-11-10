"""Bind MCP editing and dialogue-review tools to application job operations."""

import base64
from typing import Optional

from clipflow.interfaces.mcp.prompts import SERVER_INSTRUCTIONS
from clipflow.planning.defaults import DEFAULT_TARGET_THEME


def create_server(jobs):
    """Bind MCP tools to application operations without starting a transport."""
    import anyio
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ImageContent, ToolAnnotations

    server = FastMCP("ClipFlow", instructions=SERVER_INSTRUCTIONS)
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @server.tool(annotations=write, structured_output=False)
    def start_edit(
        videos: list[str],
        audio: str,
        brief: str = DEFAULT_TARGET_THEME,
        duration: float = 40,
        model: Optional[str] = None,
        catalog_path: Optional[str] = None,
        music_interpretation_path: Optional[str] = None,
        max_model_requests: int = 16,
        dialogue: bool = False,
        transcript_path: Optional[str] = None,
        dialogue_retrieval: bool = False,
        voice_budget_seconds: Optional[float] = None,
        dialogue_keywords: Optional[str] = None,
        scene_workers: int = 4,
        description_workers: int = 4,
    ) -> dict:
        """Start a catalog edit from one workspace video and music track.

        Source indexing and bounded descriptions are prepared automatically.
        The connected agent supplies all visual and editorial answers within
        max_model_requests, including preparation and repairs. Musical timing
        adapts to measured events and optional existing audio interpretation.
        Set model only when the connected agent's actual identity is known.
        No new external audio request is started.
        dialogue=True builds a whole original-voice trial and isolates selected cues.
        Optional transcript_path supplies source SpeechAnalysis JSON instead of local ASR.
        dialogue_retrieval=True uses scoped keyword planning and bounded original context.
        voice_budget_seconds limits total story speech; dialogue_keywords skips query planning.
        scene_workers controls local scene inspection (1–8); 1 runs sequentially.
        description_workers bounds simultaneous independent description batches (1–8).
        Use pending_request_ids from status and fetch each request by its request_id.
        Dependent editorial stages remain ordered; 1 keeps description calls sequential.
        Unknown delivery remains needs_audition in the dialogue report. Inspect all
        scene cards, including final trims; render_edit/import_edit_to_ae remain available.
        """
        return jobs.start_edit(
            videos,
            audio,
            brief=brief,
            duration=duration,
            model=model,
            catalog_path=catalog_path,
            music_interpretation_path=music_interpretation_path,
            max_model_requests=max_model_requests,
            dialogue=dialogue,
            transcript_path=transcript_path,
            scene_workers=scene_workers,
            description_workers=description_workers,
            **(
                dict(
                    dialogue_retrieval=dialogue_retrieval,
                    voice_budget_seconds=voice_budget_seconds,
                    dialogue_keywords=dialogue_keywords,
                )
                if dialogue_retrieval or voice_budget_seconds is not None or dialogue_keywords is not None
                else {}
            ),
        )

    @server.tool(annotations=read, structured_output=False)
    async def get_edit_status(job_id: str, wait_seconds: float = 0) -> dict:
        """Read progress, pending request IDs, errors, and outputs; wait at most 20 seconds."""
        return await anyio.to_thread.run_sync(lambda: jobs.status(job_id, wait_seconds))

    @server.tool(annotations=read, structured_output=False)
    def get_model_request(job_id: str, request_id: Optional[str] = None) -> dict:
        """Read a named pending request; omitted request_id selects the oldest unanswered one."""
        return jobs.request(job_id, request_id) if request_id is not None else jobs.request(job_id)

    @server.tool(annotations=read, structured_output=False)
    def get_scene_card(job_id: str, request_id: str, scene_id: int):
        """View sampled visual evidence for an exact pending request and scene ID."""
        card = jobs.card(job_id, request_id, scene_id)
        return [
            ImageContent(
                type="image", data=base64.b64encode(card.image_bytes).decode("ascii"), mimeType=card.mime_type
            )
        ]

    @server.tool(annotations=write, structured_output=False)
    def submit_model_response(job_id: str, request_id: str, response: str) -> dict:
        """Submit a JSON string matching the request schema; invalid answers remain pending.

        Inspect visual evidence before answering. Repeated or stale request IDs
        fail. A semantic validation error can produce a new repair request.
        """
        return jobs.submit(job_id, request_id, response)

    @server.tool(annotations=write, structured_output=False)
    def cancel_edit(job_id: str) -> dict:
        """Cancel cooperatively; active native media work may finish before stopping."""
        return jobs.cancel(job_id)

    @server.tool(annotations=write, structured_output=False)
    def render_edit(job_id: str) -> dict:
        """Start rendering a completed plan to preview.mp4; poll status for completion."""
        return jobs.render(job_id)

    @server.tool(annotations=write, structured_output=False)
    def inspect_edit(job_id: str) -> dict:
        """Export exact selected-cut image evidence and an HTML review for a completed edit."""
        return jobs.inspect(job_id)

    @server.tool(annotations=write, structured_output=False)
    async def import_edit_to_ae(job_id: str) -> dict:
        """Import a completed edit into the open ClipFlow CEP panel in After Effects.

        Repeat this tool with the same job_id while state is pending; it reads
        the receipt without creating another composition. Completed means AE
        confirmed the composition. Failed imports may leave partial AE items;
        inspect AE before manual recovery. Panel restarts invalidate receipts.
        """
        return await anyio.to_thread.run_sync(lambda: jobs.import_to_ae(job_id))

    from clipflow.interfaces.mcp.cut_audit import register_cut_audit_tools

    register_cut_audit_tools(server, getattr(jobs, "workspace", None))
    from clipflow.interfaces.mcp.batch import register_batch_tools

    register_batch_tools(server, jobs)
    return server
