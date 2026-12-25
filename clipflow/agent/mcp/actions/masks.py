"""MCP handlers for subject masks: segmentation, keys, refinement and their review."""

import base64
import json
from typing import List, Literal, Optional
from uuid import uuid4


def register_masks(server, jobs, read, write):
    """Bind subject masks: segmentation, keys, refinement and their review."""
    import anyio
    from mcp.types import ImageContent, TextContent

    from clipflow.picture.segmentation import layer_masks
    from clipflow.picture.segmentation.mask_tools import KeyRecipe, MaskEdges, MatteCleanup

    @server.tool(annotations=write)
    async def segment_mask(video: str, start_frame: int, duration_frames: int,
                           seed_frame: int, box: tuple[float, float, float, float],
                           mask_id: str = "",
                           positive: Optional[list[tuple[float, float]]] = None,
                           negative: Optional[list[tuple[float, float]]] = None,
                           model: Literal["fast", "balanced", "quality"] = "balanced",
                           ranked: bool = False) -> dict:
        """Isolate a moving subject for a cutout or background treatment with local SAM 2.1.

        Track one CFR shot. For a time map, track the rendered output on its new frame grid.
        Set ranked=true to choose among seed masks by point agreement, confidence and box spill.
        Review with inspect_mask before using the mask in add_overlay. No download.
        Frame indices are absolute, zero-based. Box is left, top, right, bottom in pixels.
        Use only for subject isolation. Check list_masks for existing work first.
        Omit mask_id for a new ID. Reusing a name creates a new version.
        Use inspect_mask with mode="overview" or mode="detail" for edge pixels.
        """
        return await anyio.to_thread.run_sync(
            lambda: layer_masks.segment(jobs.workspace, video, mask_id or "mask_" + uuid4().hex,
                                        start_frame, duration_frames, seed_frame, box,
                                        positive or [], negative or [], model, **({"ranked": True} if ranked else {}))
        )

    @server.tool(annotations=write)
    async def correct_mask(mask_id: str, frame: int, box: tuple[float, float, float, float],
                           positive: Optional[list[tuple[float, float]]] = None,
                           negative: Optional[list[tuple[float, float]]] = None,
                           model: Literal["fast", "balanced", "quality"] = "balanced",
                           version: Optional[int] = None, ranked: bool = False) -> dict:
        """Replace prompts at an absolute frame and retrack the tail into a new version.

        Use inspect_mask with mode="compare" and compare_to set to the previous version.
        Use activate_mask to undo if another part of the object was lost.
        """
        return await anyio.to_thread.run_sync(
            lambda: layer_masks.correct(jobs.workspace, mask_id, frame, box, positive or [], negative or [],
                                        model, version, **({"ranked": True} if ranked else {}))
        )

    @server.tool(annotations=write)
    async def key_mask(video: str, mask_id: str, start_frame: int, duration_frames: int, key: KeyRecipe) -> dict:
        """Create a chroma, color, luma or alpha mask on a CFR video range."""
        return await anyio.to_thread.run_sync(layer_masks.key_video, jobs.workspace, video, mask_id,
                                               start_frame, duration_frames, key)

    @server.tool(annotations=read)
    async def list_masks() -> dict:
        """List active versions, source clocks, prompts and saved mask histories.

        Use inspect_mask with mode="overview" or mode="compare" with compare_to.
        Use activate_mask for rollback or pin a version on a layer.
        """
        records = await anyio.to_thread.run_sync(layer_masks.registry(jobs.workspace).list_masks)
        return {"masks": [m.model_dump(mode="json") for m in records]}

    @server.tool(annotations=write)
    async def activate_mask(mask_id: str, version: int) -> dict:
        """Undo or redo by selecting an existing verified version without deleting history."""
        track = await anyio.to_thread.run_sync(layer_masks.registry(jobs.workspace).activate, mask_id, version)
        return {"mask_id": mask_id, "version": version, "track": track.model_dump(mode="json")}

    @server.tool(annotations=read, structured_output=False)
    async def inspect_mask_sequence(
        mask_id: str, version: Optional[int] = None, compare_to: Optional[int] = None,
        frames: Optional[List[int]] = None, count: int = 5, video: Optional[str] = None,
    ):
        """Review a mask or compare versions on a single compact JPEG with frame numbers.

        Omit frames for 1-8 automatic picks using coverage changes and timeline anchors.
        Motion can trigger a pick. Supply 1-8 absolute frames to override. With compare_to,
        rows show the earlier selection, requested version and changes (red loss, green gain).
        Use inspect_mask for original-size detail. No mask is changed.
        """
        info, data = await anyio.to_thread.run_sync(
            layer_masks.inspect_sequence, jobs.workspace, mask_id, version, compare_to, frames, count, video
        )
        return [TextContent(type="text", text=json.dumps(info)),
                ImageContent(type="image", data=base64.b64encode(data).decode(), mimeType="image/jpeg")]

    @server.tool(annotations=read, structured_output=False)
    async def inspect_mask(
        mask_id: str,
        frame: Optional[int] = None,
        version: Optional[int] = None,
        mode: Literal["detail", "overview", "compare"] = "detail",
        frames: Optional[List[int]] = None,
        compare_to: Optional[int] = None,
        count: int = 5,
    ):
        """Inspect a mask without modifying it.

        Detail returns original-size PNGs for one absolute frame.
        Overview returns a JPEG sheet for 1–8 frames.
        Compare shows changes against another version.
        """
        if mode == "detail":
            if frame is None or frames is not None or compare_to is not None:
                raise ValueError("Detail requires one frame.")
            images = await anyio.to_thread.run_sync(
                layer_masks.inspect_frame,
                jobs.workspace, mask_id, frame, version
            )
            return [
                ImageContent(
                    type="image",
                    data=base64.b64encode(data).decode(),
                    mimeType="image/png",
                )
                for data in images
            ]

        if frame is not None:
            raise ValueError("Use frames for overview or compare.")
        if (mode == "compare") != (compare_to is not None):
            raise ValueError("Only compare requires compare_to.")

        return await inspect_mask_sequence(
            mask_id, version, compare_to, frames, count
        )

    @server.tool(annotations=write)
    async def refine_mask(mask_id: str, version: Optional[int] = None,
                          edges: Optional[MaskEdges] = None, cleanup: Optional[MatteCleanup] = None) -> dict:
        """Append one reversible edge or matte cleanup pass. Supply exactly one setting."""
        if (edges is None) == (cleanup is None):
            raise ValueError("Select either edges or cleanup.")
        store = layer_masks.registry(jobs.workspace)
        op = store.refine_edges if edges is not None else store.clean_matte
        result = await anyio.to_thread.run_sync(op, mask_id, edges or cleanup, version)
        return {"mask_id": mask_id, **result.model_dump(mode="json")}

    @server.tool(annotations=write)
    async def combine_masks(output_id: str, left_id: str,
                            operation: Literal["union", "intersect", "subtract", "multiply", "invert"],
                            right_id: Optional[str] = None, left_version: Optional[int] = None,
                            right_version: Optional[int] = None) -> dict:
        """Combine aligned tracks into a new version. Invert uses only the left track."""
        store = layer_masks.registry(jobs.workspace)
        result = await anyio.to_thread.run_sync(lambda: store.combine(
            output_id, left_id, right_id, operation=operation,
            left_version=left_version, right_version=right_version))
        return {"mask_id": output_id, **result.model_dump(mode="json")}
