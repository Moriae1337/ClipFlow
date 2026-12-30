"""MCP handlers for subject masks: segmentation, correction and review."""

import json
from typing import List, Literal, Optional
from uuid import uuid4

from clipflow.agent.mcp.replies import image_content


def register_masks(server, workspace, read, write):
    """Bind subject masks: segmentation, correction and review."""
    from anyio.to_thread import run_sync
    from mcp.types import TextContent

    from clipflow.picture.segmentation import layer_masks

    @server.tool(annotations=write)
    async def segment_mask(video: str, start_frame: int, duration_frames: int, seed_frame: int,
                           box: tuple[float, float, float, float], mask_id: str = "",
                           positive: Optional[list[tuple[float, float]]] = None,
                           negative: Optional[list[tuple[float, float]]] = None,
                           model: Literal["fast", "balanced"] = "balanced",
                           ranked: bool = False) -> dict:
        """Isolate a moving subject for a cutout or background treatment with local SAM 2.1.

        Track one CFR shot. For a time map, track the rendered output on its new frame grid.
        Set ranked=true to choose among seed masks by point agreement, confidence and box spill.
        Review with inspect_mask_sequence before using the mask in a script. No download.
        Frame indices are absolute, zero-based. Box is left, top, right, bottom in pixels.
        Omit mask_id for a new ID. Reusing a name creates a new version.
        """
        return await run_sync(
            lambda: layer_masks.segment(workspace, video, mask_id or "mask_" + uuid4().hex,
                                        start_frame, duration_frames, seed_frame, box,
                                        positive or [], negative or [], model, ranked=ranked)
        )

    @server.tool(annotations=write)
    async def correct_mask(mask_id: str, frame: int, box: tuple[float, float, float, float],
                           positive: Optional[list[tuple[float, float]]] = None,
                           negative: Optional[list[tuple[float, float]]] = None,
                           model: Literal["fast", "balanced"] = "balanced",
                           version: Optional[int] = None, ranked: bool = False) -> dict:
        """Replace prompts at an absolute frame and retrack the tail into a new version.

        Use inspect_mask_sequence with compare_to set to the previous version.
        Pass version to correct an earlier revision.
        """
        return await run_sync(
            lambda: layer_masks.correct(workspace, mask_id, frame, box, positive or [], negative or [],
                                        model, version, ranked=ranked)
        )

    @server.tool(annotations=read, structured_output=False)
    async def inspect_mask_sequence(mask_id: str, version: Optional[int] = None, compare_to: Optional[int] = None,
                                    frames: Optional[List[int]] = None, count: int = 5,
                                    video: Optional[str] = None):
        """Review a mask or compare versions on a single compact JPEG with frame numbers.

        Omit frames for 1-8 automatic picks using coverage changes and timeline anchors.
        Motion can trigger a pick. Supply 1-8 absolute frames to override. With compare_to,
        rows show the earlier selection, requested version and changes (red loss, green gain).
        For original-size detail use layer_masks.inspect_frame in Python.
        """
        info, data = await run_sync(layer_masks.inspect_sequence, workspace, mask_id, version, compare_to,
                                    frames, count, video)
        return [TextContent(type="text", text=json.dumps(info)),
                image_content(data)]
