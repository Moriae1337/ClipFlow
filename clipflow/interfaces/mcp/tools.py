"""Bind MCP editing and dialogue-review tools to application job operations."""

import base64
import json
from typing import List, Optional, Union

from clipflow.interfaces.mcp.prompts import SERVER_INSTRUCTIONS
from clipflow.planning.defaults import DEFAULT_TARGET_THEME

# Inline image budget per get_model_requests call; remaining cards are fetched individually.
MAX_INLINE_CARD_BYTES = 8 * 1024 * 1024
# Antigravity spills long tool text into a file and parses it with scripts
# (chapter 1 trial, 2026-11-16: ~1.1 MB result took ~6 min). Images always go to a media
# file and are read in ~3-7 s at 20 KB-2 MB (size probe, 2026-11-24), so only text counts here.
MAX_BATCH_RESPONSE_BYTES = 320 * 1024
# Safety cap for base64 sheet images in one get_model_requests reply.
MAX_BATCH_IMAGE_BYTES = 8 * 1024 * 1024


def create_server(jobs):
    """Bind MCP tools to application operations without starting a transport."""
    import anyio
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ImageContent, TextContent, ToolAnnotations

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
        max_model_requests: Optional[int] = None,
        dialogue: bool = False,
        transcript_path: Optional[str] = None,
        dialogue_retrieval: bool = False,
        voice_budget_seconds: Optional[float] = None,
        dialogue_keywords: Optional[str] = None,
        scene_workers: int = 4,
        description_workers: int = 4,
        block_selection: Optional[str] = None,
        music_start: Optional[float] = None,
    ) -> dict:
        """Start a short catalog edit (at most 40 s) from one workspace video and music track.

        For a whole song or any longer music use start_song_edit instead.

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
        block_selection: a ready chapter block selection; only its blocks' shots
        are described and cut. Not available with dialogue=True yet.
        music_start: song second where this edit's music begins (e.g. a chapter's
        music_start); the edit then covers exactly [music_start, music_start + duration].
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
            **({"block_selection": block_selection} if block_selection is not None else {}),
            **({"music_start": music_start} if music_start is not None else {}),
        )

    @server.tool(annotations=write, structured_output=False)
    def start_song_edit(
        video: str,
        audio: str,
        brief: str,
        model: Optional[str] = None,
        catalog_path: Optional[str] = None,
        max_model_requests: int = 300,
        scene_workers: int = 4,
        description_workers: int = 4,
        vision_provider: Optional[str] = None,
        dialogue: bool = False,
        voice_budget_seconds: Optional[float] = None,
        quality: str = "balanced",
        chapter_workers: Optional[int] = None,
        plan_attempts: Optional[int] = None,
        duration: Optional[float] = None,
        music_start: Optional[float] = None,
    ) -> dict:
        """Make one edit for the whole song: source map, chapters, join and render in one job.

        Answer every request until the job completes; outputs.preview is the final video.
        A chapter that ends as a draft is kept; outputs.draft_review lists its shots to check.
        Pass model only when the connected agent's actual identity is known; the same model
        lets a repeated run reuse earlier answers. vision_provider ("gemini", "openai" or
        "anthropic") answers shot descriptions, search checks and block summaries through that API,
        in parallel; the remaining requests still come to you.
        dialogue=True first chooses one story of the characters' own lines for the whole song
        (outputs voice_story); voice_budget_seconds caps their total length, the whole song by default.
        quality trades care for speed: "draft" (1 plan per chapter), "balanced" (2) or "best" (3);
        chapter_workers (chapters at once, 1-4) and plan_attempts (1-3) override the preset.
        duration edits only that many seconds of the song (10 or more), the liveliest part
        unless music_start sets where it begins.
        """
        return jobs.start_song_edit(
            video,
            audio,
            brief,
            model=model,
            catalog_path=catalog_path,
            max_model_requests=max_model_requests,
            scene_workers=scene_workers,
            description_workers=description_workers,
            vision_provider=vision_provider,
            dialogue=dialogue,
            voice_budget_seconds=voice_budget_seconds,
            quality=quality,
            chapter_workers=chapter_workers,
            plan_attempts=plan_attempts,
            duration=duration,
            music_start=music_start,
        )

    @server.tool(annotations=write, structured_output=False)
    def revise_chapter(
        job_id: str, chapter: int, note: str = "", pace: Optional[str] = None,
        restore_version: Optional[int] = None,
    ) -> dict:
        """Redo one chapter of a start_song_edit job with the user's correction.

        chapter is the zero-based index from outputs.chapters_ready. note says what to change in
        content terms, e.g. "fewer close-ups, more of the water fight"; pace "faster" or "slower"
        changes how often shots are cut. While the song runs, the correction goes ahead of chapters
        that have not started and its new version appears in chapters_ready; status.revisions shows
        its state. A worse redo keeps the previous version; restore_version brings back an earlier
        one (0 is the first) when the user liked it more. After the song has completed, this
        starts a short follow-up job that reuses every earlier answer: answer its requests as usual.
        """
        return jobs.revise_chapter(job_id, chapter, note=note, pace=pace, restore_version=restore_version)

    @server.tool(annotations=read, structured_output=False)
    def list_steps() -> list:
        """List the pipeline steps that run alone: their inputs, output and whether they need a model."""
        from clipflow.application.steps import list_steps as describe

        return describe()

    @server.tool(annotations=write, structured_output=False)
    async def run_step(
        step: str, inputs: dict, model: Optional[str] = None, max_model_requests: int = 40
    ) -> dict:
        """Run one pipeline step on workspace files, e.g. retime a chapter's assembly.json to another song.

        inputs maps the step's input names from list_steps to paths, numbers or text. A step with
        needs_model starts a job: answer its requests as for start_block_map, then read outputs from
        get_edit_status. model reuses the answers of an earlier job of that model name. Use
        start_song_edit for a whole edit; use this only when the user asks for one part.
        """
        return await anyio.to_thread.run_sync(
            lambda: jobs.run_step(step, inputs, model=model, max_model_requests=max_model_requests)
        )

    @server.tool(annotations=write, structured_output=False)
    def start_block_map(
        video: str,
        catalog_path: Optional[str] = None,
        block_indexes: Optional[list[int]] = None,
        model: Optional[str] = None,
        max_model_requests: int = 100,
        speech: bool = False,
        workers: int = 1,
    ) -> dict:
        """Summarize ~30 s blocks of an indexed source, one sheet request per block.

        block_indexes limits a bounded trial; omit it to map every block.
        speech=True adds lines of the latest stored transcript to each block.
        workers (1-8) publishes that many block requests at once; fetch them together with
        get_model_requests(max_requests=workers) and answer with one submit_model_responses.
        """
        return jobs.start_block_map(
            video,
            catalog_path=catalog_path,
            block_indexes=block_indexes,
            model=model,
            max_model_requests=max_model_requests,
            speech=speech,
            workers=workers,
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
    def get_model_requests(
        job_id: str, max_requests: int = 1, layout: str = "sheet", include_schema: bool = True
    ):
        """Read pending requests with their scene evidence inline.

        layout="sheet" sends one labelled image per request (SCENE <scene_id> headers);
        layout="cards" sends each scene card separately. include_schema=False keeps only
        the title of a response_schema you have already seen.
        Stops adding requests past ~320 KB of text or 8 MB of images; the reply then says how many remain.
        """
        if type(max_requests) is not int or not 1 <= max_requests <= 8:
            raise ValueError("max_requests must be an integer from 1 to 8")
        if layout not in ("sheet", "cards"):
            raise ValueError('layout must be "sheet" or "cards"')
        content: List[Union[TextContent, ImageContent]] = []
        inline = text_size = image_size = 0
        pending = jobs.pending_ids(job_id)[:max_requests]
        for count, request_id in enumerate(pending):
            request = jobs.request(job_id, request_id)
            if not include_schema:
                request = {**request, "response_schema": {"title": request["response_schema"].get("title")}}
            # One value per line: agents that spill large results to a file read it in line chunks.
            parts: List[Union[TextContent, ImageContent]] = [TextContent(type="text", text=json.dumps(request, indent=0))]
            if layout == "sheet" and request["scene_cards"]:
                # One image per request: agents that inspect each image as a step take one step.
                from clipflow.scenes.adapters.cards import compose_batch_sheet

                cards = [jobs.card(job_id, request_id, c["scene_id"]) for c in request["scene_cards"]]
                parts.append(TextContent(
                    type="text", text=f"request_id={request_id} sheet: each SCENE header is the scene_id"))
                parts.append(ImageContent(type="image", mimeType="image/jpeg",
                                          data=base64.b64encode(compose_batch_sheet(cards)).decode("ascii")))
            else:
                for card in request["scene_cards"]:
                    image = jobs.card(job_id, request_id, card["scene_id"])
                    if inline + len(image.image_bytes) > MAX_INLINE_CARD_BYTES:
                        parts.append(TextContent(type="text", text=json.dumps(
                            {"request_id": request_id, "scene_id": card["scene_id"], "inline": False,
                             "fetch_with": "get_scene_card"})))
                        continue
                    inline += len(image.image_bytes)
                    parts.append(TextContent(
                        type="text", text=f"request_id={request_id} scene_id={card['scene_id']}"))
                    parts.append(ImageContent(type="image", mimeType=image.mime_type,
                                              data=base64.b64encode(image.image_bytes).decode("ascii")))
            text = sum(len(p.text) for p in parts if isinstance(p, TextContent))
            image = sum(len(p.data) for p in parts if isinstance(p, ImageContent))
            if count and (text_size + text > MAX_BATCH_RESPONSE_BYTES
                          or image_size + image > MAX_BATCH_IMAGE_BYTES):
                content.append(TextContent(type="text", text=json.dumps(
                    {"more_pending": len(pending) - count, "reason": "response size limit; call again"})))
                break
            text_size += text
            image_size += image
            content.extend(parts)
        return content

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
        """Submit a JSON string matching the request schema; a rejected answer stays pending.

        Inspect visual evidence before answering. Repeated or stale request IDs fail. When an answer
        is rejected, fix what the error names and submit again for the same request_id.
        """
        return jobs.submit(job_id, request_id, response)

    @server.tool(annotations=write, structured_output=False)
    def submit_model_responses(job_id: str, responses: dict[str, str]) -> dict:
        """Submit several independent JSON answers; each is validated on its own.

        Invalid answers stay pending and are reported per request_id; valid siblings are delivered.
        """
        results = {}
        for request_id, response in responses.items():
            try:
                jobs.submit(job_id, request_id, response)
                results[request_id] = "accepted"
            except Exception as error:
                results[request_id] = f"rejected: {error}"
        return {"results": results, "status": jobs.status(job_id, 0)}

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
