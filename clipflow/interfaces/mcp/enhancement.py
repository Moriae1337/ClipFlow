"""Expose bounded local comparison and separate enhanced exports."""

from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

Model = Literal["lanczos", "general", "anime", "realbasicvsr"]


def register_enhancement(server, jobs, read):
    """Bind the same operations for compact and full servers."""
    import anyio
    from mcp.types import ToolAnnotations

    from clipflow.rendering import enhancement as sr
    from clipflow.rendering import enhancement_models as registry
    from clipflow.rendering.enhancement import Enhancement

    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)

    @server.tool(annotations=read)
    def list_enhancement_models() -> dict:
        """List local upscale models, trade-offs, runtime availability and download sizes."""
        return {"models": registry.list_enhancement_models()}

    def run(video, operation, **options):
        ws = jobs.workspace
        source = ws.video(video, allow_generated=True)
        folder = ws.create_run("enhancement-" + uuid4().hex)
        result = operation(source, folder / "result.mp4", **options)
        for key in ("output", "still"):
            if key in result:
                result[key] = Path(result[key]).relative_to(ws.root).as_posix()
        return result

    @server.tool(annotations=write)
    async def compare_enhancement(
        video: str,
        models: Optional[list[Model]] = None,
        seconds: float = 0,
        duration: float = 1,
        x: float = 0.5,
        y: float = 0.5,
        scale: Literal[2, 3, 4] = 2,
        strength: float = 0.65,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        download: bool = False,
    ) -> dict:
        """Compare 1-4 models on the same crop, returning a silent MP4 and PNG. Defaults to all four.

        Choose the center x,y in 0-1, start seconds and up to 3 seconds (96 frames max).
        Download only with permission to fetch missing pinned weights. No video leaves this computer.
        """
        return await anyio.to_thread.run_sync(
            lambda: run(
                video,
                sr.compare_enhancement,
                models=list(registry.MODELS) if models is None else models,
                seconds=seconds,
                duration=duration,
                x=x,
                y=y,
                scale=scale,
                strength=strength,
                device=device,
                download=download,
            )
        )

    @server.tool(annotations=write)
    async def enhance_video(video: str, enhancement: Enhancement) -> dict:
        """Export a new 2x, 3x or 4x MP4 with copied audio. Requires zero-start CFR 8-bit SDR.

        Set enhancement.model, scale, strength (0 = Lanczos, 1 = full model), device, and download.
        Enable download only with permission for missing weights. Inspect output for invented detail.
        """
        return await anyio.to_thread.run_sync(lambda: run(video, sr.enhance_video, enhancement=enhancement))
