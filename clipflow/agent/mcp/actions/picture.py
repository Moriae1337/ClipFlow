"""Interpolation and video enhancement."""

from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

Model = Literal["lanczos", "general", "anime", "realbasicvsr"]


def register_picture(server, workspace, read, write):
    """Bind time maps and enlargement."""
    from anyio.to_thread import run_sync

    from clipflow.core.contracts.plan import EditPlan
    from clipflow.picture.rendering.enhance import enhancement as sr
    from clipflow.picture.rendering.enhance import enhancement_models as registry
    from clipflow.picture.rendering.enhance.enhancement import Enhancement

    @server.tool(annotations=write)
    async def render_time_map(plan: EditPlan, width: int = 1280, height: int = 720, fps: int = 30) -> dict:
        """Render slow motion, reverse, clip effects, transitions or time maps to an MP4 and editable plan.

        For smooth slow motion within one shot, pair clip.time_map with clip.interpolation="rife"
        when available. Check mapped_decisions.rife for emitted frames and motion_review for warnings.
        Use workspace video paths and a separate audio file for music_path. A time_map is optional.
        For another output shape set clip.framing (x, y center and zoom), which crops the original pixels.
        Scaling a letterboxed picture with transform blurs it.
        Set clip.effect_stack.effects in order (transform, motion_tile, camera_shake, mask, blur,
        directional_blur, zoom_blur, opacity, flash, chromatic_aberration).
        See the clipflow-picture reference effect-controls.md for units and ranges.
        For transitions set plan.transition_fps equal to fps, zero-based after_clip and duration_frames.

        Check song timing and frames first. Set clip time_map.keyframes with clip-local
        at and video-relative source seconds. A lower source at the next key plays backward, an equal
        one holds. source_start and source_end stay the lowest and highest source. Place clips on the original music clock.
        Split shots at hard cuts. Keep dialogue at 1x. Per mapped clip choose interpolation
        off (default), rife (continuous), film (nearest eighth), or auto (prefer RIFE).
        Use matching SDR YUV420P source sizes. Inspect output and mapped_decisions.
        """
        from clipflow.editing.project.time_map_render import render_time_map as render

        return await run_sync(render, workspace, plan, width, height, fps)

    def run(video, operation, **options):
        ws = workspace
        source = ws.video(video, allow_generated=True)
        folder = ws.create_run("enhancement-" + uuid4().hex)
        result = operation(source, folder / "result.mp4", **options)
        for key in ("output", "still"):
            if key in result:
                result[key] = Path(result[key]).relative_to(ws.root).as_posix()
        return result

    external_write = write.model_copy(update={"openWorldHint": True})

    @server.tool(annotations=external_write)
    async def compare_enhancement(video: str, models: Optional[list[Model]] = None, seconds: float = 0,
                                  duration: float = 1, x: float = 0.5, y: float = 0.5, scale: Literal[2, 3, 4] = 2,
                                  strength: float = 0.65, device: Literal["auto", "cpu", "cuda"] = "auto",
                                  download: bool = False) -> dict:
        """Compare 1-4 models on the same crop, returning a silent MP4 and PNG. Defaults to all four.

        Choose the center x,y in 0-1, start seconds and up to 3 seconds (96 frames max).
        Download only with permission to fetch missing pinned weights. No video leaves this computer.
        """
        return await run_sync(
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

    @server.tool(annotations=external_write)
    async def enhance_video(video: str, enhancement: Enhancement) -> dict:
        """Export a new 2x, 3x or 4x MP4 with copied audio. Requires zero-start CFR 8-bit SDR.

        Set enhancement.model, scale, strength (0 = Lanczos, 1 = full model), device, and download.
        Enable download only with permission for missing weights. Inspect output for invented detail.
        """
        return await run_sync(lambda: run(video, sr.enhance_video, enhancement=enhancement))
