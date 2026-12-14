"""Connected-agent control of durable multi-video jobs; all paths remain workspace scoped."""

import base64
from typing import Literal, Optional

from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS


def register_batch_tools(server, jobs):
    import anyio
    from mcp.types import ImageContent, ToolAnnotations

    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    def batches():
        result = getattr(jobs, "batches", None)
        if result is None:
            raise ValueError("No configured batch workspace")
        return result

    def manager(job_type: str):
        return jobs if job_type == "edit" else batches()

    meta = {"clipflow/category": "jobs"}

    @server.tool(annotations=read, structured_output=False, meta=meta)
    async def get_job_status(
        job_id: str,
        job_type: Literal["edit", "batch"],
        wait_seconds: float = 0,
    ) -> dict:
        """Read edit or batch progress, errors and outputs. Wait up to 20 seconds."""
        return await anyio.to_thread.run_sync(
            manager(job_type).status, job_id, wait_seconds
        )

    @server.tool(annotations=write, structured_output=False, meta=meta)
    def cancel_job(
        job_id: str,
        job_type: Literal["edit", "batch"],
    ) -> dict:
        """Request cooperative cancellation of an edit or batch job."""
        return manager(job_type).cancel(job_id)

    @server.tool(annotations=read, structured_output=False, meta=meta)
    def get_job_scene_card(
        job_id: str,
        job_type: Literal["edit", "batch"],
        request_id: str,
        scene_id: int,
    ):
        """Return visual evidence for a pending edit or batch request."""
        card = manager(job_type).card(job_id, request_id, scene_id)
        return [ImageContent(
            type="image", data=base64.b64encode(card.image_bytes).decode("ascii"),
            mimeType=card.mime_type,
        )]

    @server.tool(annotations=write, structured_output=False)
    def start_batch(
        folder: str,
        audio: str,
        queries: list[str],
        brief: str = "",
        duration: float = DEFAULT_EDIT_SECONDS,
        workers: int = 4,
        window_seconds: float = 60,
        decoder_threads: int = 0,
        scene_workers: int = 4,
        descriptions_per_video: int = 5,
        max_model_requests: int = 64,
        render: bool = True,
    ) -> dict:
        """Start a durable multi-video first cut from a dedicated workspace video folder.

        Runs fair indexing, bounded descriptions, global fusion, preview and sampled
        trim/cut audit. No external model API is called.
        Poll get_job_status with job_type="batch".
        When awaiting_model, read the request and EVERY scene card,
        then submit matching JSON.
        Native cancellation is cooperative. Completed means ready for human review,
        never automatic editorial approval. A private catalog excludes unrelated libraries.
        """
        return batches().start(
            folder,
            audio,
            queries=queries,
            brief=brief,
            duration=duration,
            workers=workers,
            window_seconds=window_seconds,
            decoder_threads=decoder_threads,
            scene_workers=scene_workers,
            descriptions_per_video=descriptions_per_video,
            max_model_requests=max_model_requests,
            render=render,
        )

    @server.tool(annotations=read, structured_output=False)
    def list_batch_jobs() -> list[dict]:
        """Discover saved batch job IDs, stage progress and pending request IDs after restart."""
        return batches().list_jobs()

    @server.tool(annotations=read, structured_output=False)
    async def get_batch_status(job_id: str, wait_seconds: float = 0) -> dict:
        """Read durable stage progress, errors and outputs; wait at most twenty seconds."""
        return await anyio.to_thread.run_sync(lambda: batches().status(job_id, wait_seconds))

    @server.tool(annotations=write, structured_output=False)
    def resume_batch(job_id: str, max_model_requests: Optional[int] = None) -> dict:
        """Resume interrupted/cancelled work without rerunning completed stages.

        An unanswered request keeps its ID and evidence after restart. A larger explicit
        max_model_requests raises a depleted handoff budget, at most 1000. Modified inputs
        or completed artifacts stop recovery instead of silently changing the edit.
        """
        return batches().resume(job_id, max_model_requests=max_model_requests)

    @server.tool(annotations=write, structured_output=False)
    def cancel_batch(job_id: str) -> dict:
        """Request cooperative cancellation; native work can finish before it acknowledges stop."""
        return batches().cancel(job_id)

    @server.tool(annotations=read, structured_output=False)
    def get_batch_model_request(job_id: str) -> dict:
        """Read a persisted prompt, schema, exact context, validation error and image card IDs."""
        return batches().request(job_id)

    @server.tool(annotations=read, structured_output=False)
    def get_batch_scene_card(job_id: str, request_id: str, scene_id: int):
        """View a verified JPEG for the current request; inspect every card before answering."""
        card = batches().card(job_id, request_id, scene_id)
        return [
            ImageContent(
                type="image", data=base64.b64encode(card.image_bytes).decode("ascii"), mimeType=card.mime_type
            )
        ]

    @server.tool(annotations=write, structured_output=False)
    def submit_batch_model_response(job_id: str, request_id: str, response: str) -> dict:
        """Save one validated JSON answer and continue automatically when the native gate is free.

        Invalid or context-infeasible answers stay pending for correction. Stale IDs fail.
        Answers and evidence survive server restart. If another operation is active, the
        saved answer is retained; call resume_batch when it finishes.
        """
        return batches().submit(job_id, request_id, response)
