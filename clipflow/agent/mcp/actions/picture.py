"""Color, frame samples and larger video."""

from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from clipflow.agent import media_tools
from clipflow.agent.mcp.replies import with_sheets

Model = Literal["lanczos", "general", "anime", "realbasicvsr"]


def register_picture(server, jobs, read, write):
    """Bind titles, color, frame samples and enlargement."""
    from anyio.to_thread import run_sync

    from clipflow.core.contracts.plan import EditPlan
    from clipflow.picture.rendering.enhance import enhancement as sr
    from clipflow.picture.rendering.enhance import enhancement_models as registry
    from clipflow.picture.rendering.enhance.enhancement import Enhancement
    from clipflow.picture.rendering.grade import (
        NEUTRAL,
        Bloom,
        ColorMask,
        FilmGrain,
        Glow,
        LumaMask,
        PrimaryGrade,
        SelectiveColor,
        Vignette,
        render_grade_preview,
        validate_grade,
    )

    @server.tool(annotations=write)
    async def preview_grade(video: str, start: float, end: float, gradient: Optional[list[str]] = None,
                            mix: float = 0.65, curves: Optional[dict[str, list[list[float]]]] = None,
                            exposure: float = 0.0, contrast: float = 1.0, saturation: float = 1.0,
                            selective: Optional[list[SelectiveColor]] = None, luma_mask: Optional[LumaMask] = None,
                            color_mask: Optional[ColorMask] = None, bloom: Optional[Bloom] = None,
                            glow: Optional[Glow] = None, grain: Optional[FilmGrain] = None,
                            vignette: Optional[Vignette] = None) -> dict:
        """Preview color corrections on tagged SDR BT.709 video from start to end in seconds.

        Apply exposure (-3 to 3 stops), contrast (0–2 around 0.5) and saturation (0–2)
        before the gradient and curves. Defaults 0, 1, 1 preserve the original input.
        Supply a non-neutral adjustment, gradient, curve, selective color rule, bloom, glow, grain or vignette.
        The optional gradient uses 2–8 #RRGGBB stops from shadows to highlights.
        Mix controls only the gradient, from 0 (bypass) to 1 (full). Curves apply next,
        master first, then red, green and blue. Each uses 2–33 linear [input, output]
        points in [0,1] with inputs increasing from 0 to 1. Returns a fresh 8-bit MP4.
        Up to 8 selective rules run last in order. Select original hue (red 0, green 120,
        blue 240) with radius and additional feather in degrees. Skip source RGB spans
        below min_chroma. Restore 0–1 blends back original RGB before hue_shift (degrees),
        saturation (multiplier) and lightness (additive HSL offset). Rules affect all
        matching pixels, regardless of object.
        Optional luma_mask limits the entire grade by original BT.709 luma in [0,1].
        Use full strength from low to high and fade out over feather on either side.
        Optional color_mask uses the same source hue, radius, feather and min_chroma
        as selective rules. Apply the entire grade only inside that range.
        Luma and color weights multiply. Masks alone are not corrections.
        To protect a hue instead, use a selective rule with restore=1 and no color_mask.
        Optional bloom runs alone or after the masked grade, across the whole image.
        Graded BT.709 luma above threshold fades in over softness, capped at white.
        Radius is Gaussian sigma in output pixels. Tint multiplies RGB by #RRGGBB.
        Blend mode is screen or add. Intensity controls opacity from 0 (off) to 1.
        Optional glow selects original hue with hue_radius and feather in degrees
        and the same min_chroma behavior as color_mask. Tint sets the emitted #RRGGBB
        color. Radius is Gaussian sigma in output pixels. Blend mode and intensity
        work as for bloom. Glow runs alone or over the grade and bloom, outside masks.
        Optional vignette darkens edges after glow and before grain. Center_x and
        center_y run from 0 to 1 from the top left. Radius keeps the center clear,
        then feather fades to intensity (0 off, 1 black). Ellipse uses half the
        width and height as units. Circle uses half the shorter pixel dimension.
        Optional grain adds moving texture last, after vignette. Intensity 0–1 (0 off),
        size 1 fine, 2 medium or 3 coarse. Shadows and highlights scale luma noise
        from 0 to 1 at black and white with a linear transition. Monochrome defaults
        to true. Set false for additional chroma noise. Seed fixes the sequence for
        a given preview start, frame size and local FFmpeg setup.
        Use the original source for revisions and inspect_frames on the preview to compare.
        """
        def render():
            from clipflow.source.inventory import probe_color_metadata, probe_video

            primary = PrimaryGrade(exposure, contrast, saturation)
            rules = selective or []
            validate_grade(gradient, mix, curves, primary, rules, bloom, glow, grain, vignette)
            source = jobs.workspace.video(video, allow_generated=True)
            if not 0 <= start < end <= probe_video(source)["duration_seconds"]:
                raise ValueError("Preview range outside video duration")
            tags = probe_color_metadata(source)
            if tags["pixel_format"] not in ("yuv420p", "yuv420p10le") or tags["color_range"] not in ("tv", "pc"):
                raise ValueError("Expected yuv420p or yuv420p10le with known range")
            if any(tags[k] != "bt709" for k in ("color_space", "color_primaries", "color_transfer")):
                raise ValueError("Grade previews require tagged SDR BT.709")
            output = jobs.workspace.create_run("grade-" + uuid4().hex) / "preview.mp4"
            render_grade_preview(
                source, output, stream_index=tags["stream_index"], color_range=tags["color_range"],
                start=start, end=end, gradient=gradient, mix=mix, curves=curves, primary=primary,
                selective=rules, luma_mask=luma_mask, color_mask=color_mask, bloom=bloom, glow=glow,
                grain=grain, vignette=vignette,
            )
            effects = dict(vignette=vignette, grain=grain, glow=glow, bloom=bloom, color_mask=color_mask,
                           luma_mask=luma_mask)
            return {
                "preview": output.relative_to(jobs.workspace.root).as_posix(),
                "source_start": start, "source_end": end, "gradient": gradient, "mix": mix,
                **({"curves": curves} if curves else {}),
                **{key: effect.model_dump() for key, effect in effects.items() if effect is not None},
                **({"selective": [rule.model_dump() for rule in rules]} if rules else {}),
                **({"exposure": exposure, "contrast": contrast, "saturation": saturation} if primary != NEUTRAL else {}),
                **probe_video(output),
            }

        return await run_sync(render)

    @server.tool(annotations=read)
    async def analyze_color(video: str, timestamps: list[float], colors: int = 5) -> dict:
        """Measure 1–16 workspace video frames in order without indexing or rendering.

        Supply seconds from video start. Samples the first frame at or after each rounded
        stream tick. Returns actual times, tags, luma and chroma for yuv420p or yuv420p10le.
        Tagged SDR BT.709 with known range also gives RGB endpoints and 1–8 palette colors.
        Endpoint counts alone cannot establish clipping. Use inspect_frames for visual review.
        """
        return await run_sync(media_tools.analyze_color, jobs.workspace, video, timestamps, colors)

    @server.tool(annotations=write)
    async def render_time_map(plan: EditPlan, width: int = 1280, height: int = 720, fps: int = 30) -> dict:
        """Render slow motion, reverse, clip effects, transitions or time maps to an MP4 and editable plan.

        For smooth slow motion within one shot, pair clip.time_map with clip.interpolation="rife"
        when available. Check mapped_decisions.rife for emitted frames and motion_review for warnings.
        Use workspace video paths and a separate audio file for music_path. A time_map is optional.
        For another output shape set clip.framing (x, y center and zoom), which crops the original pixels.
        Scaling a letterboxed picture with transform blurs it.
        Set clip.effect_stack.effects in order (transform, motion_tile, camera_shake, mask, blur,
        directional_blur, zoom_blur, spin_blur, sharpen, camera_lens_blur, compound_blur, box_blur,
        displacement_map, turbulent_displace, wave_warp, twirl, bulge, ripple, optics_compensation,
        corner_pin, bezier_warp, polar_coordinates, mesh_warp, mirror, fractal_noise, turbulent_noise, opacity,
        glow, bloom, flash, vignette, halation, rgb_split, chromatic_aberration, light_rays, light_sweep, lens_flare, light_leaks,
        gradient_ramp, four_color_gradient, grid, checkerboard, find_edges, emboss, pixel_sort, scanlines, cartoon, chromatic_blur, edge_glow, effect_graph).
        Use effect_graph.nodes for branches. Reference input or earlier IDs. For apply set id,
        kind, source and effect. For merge set id, kind, background, foreground, blend_mode
        and opacity. The last node is the output. No external maps or nested graphs.
        Optional effect_graph.controllers maps names to scalar values or curves. Set links
        with controller, node, parameter, scale and offset. Use params.intensity for glow,
        transform.scale for motion_tile or opacity for merge. Each target accepts one link
        instead of an independent curve. Negative scale reverses the response.
        Optional link.expression evaluates up to 32 postfix tokens before scale and offset.
        Use numbers, x (controller), t (target progress 0–1), + - * min max sin_turns.
        For example ["x","x","*"] squares the sampled value. No scripts.
        Optional link.offset_frames delays x and t in local output frames (integer, default 0).
        Negative advances. Hold first/last visible samples. Leave room for delayed tails.
        For wiggle use ["x","t",6,"*",{"op":"noise","seed":7,"channel":0},"*"].
        Noise maps position to −1…1. Seed 0–4294967295 and channel 0–2 default to zero.
        For directional_blur, animate length (0 to 0.5 short sides,
        default 0.04) and angle_deg (clockwise from +x, default 0) with scalars or scalar curves.
        For zoom_blur, animate amount (0 to 0.75 radial scale change, default 0.08) and center_x,
        center_y (0 to 1 from the top left, default 0.5 each) with scalars or scalar curves.
        For spin_blur, animate angle_deg (full symmetric arc 0 to 360, default 8) and center_x,
        center_y (0 to 1, default 0.5 each). Use transform.rotation_deg for actual rotation.
        Spin Blur is local to EditPlan, with no native AE, Fusion or CapCut stack export.
        For sharpen, animate radius (0.0001 to 0.05 short sides, default 0.002) and amount
        (0 to 4, default 0.5). Alpha is preserved. High gains can cause halos and clipping.
        EditPlan sharpen has no native AE, Fusion or CapCut stack export.
        For camera_lens_blur, animate radius (0 to 0.05 short sides, default 0.01) and rotation_deg
        (clockwise from +x, default 0). Choose fixed blades=0 for a disk or 3 to 12 for a polygon.
        Uniform defocus only. No depth map or native AE, Fusion or CapCut stack export.
        For compound_blur, animate max_sigma (0 to 0.05 short sides, default 0.01). Set blur_map to
        "luma" (default), "inverted_luma" or a mask object with shape, feather and invert. White
        selects maximum blur and black stays sharp. No native AE, Fusion or CapCut stack export.
        For box_blur, animate radius_x and radius_y (0 to 0.1 short sides per pass). Default x is
        0.01. Omit y to follow x or use 0 for horizontal only. Set passes to 1–5 (default 1).
        Local EditPlan only, without native AE, Fusion or CapCut stack export.
        For mirror animate normalized center_x and center_y, amount (0–1) and angle_deg.
        The angle points toward the replaced side: 0 copies left to right, 90 top to bottom.
        Add 180 to reverse. Stack multiple mirrors in order for kaleidoscope patterns.
        For glow, bloom, flash, vignette, halation and rgb_split use params from animation_catalog
        and animated mix (0–1) on the current stack clock. Flash takes no params. Optional #RRGGBB
        tint for flash, glow, bloom or halation. Glow targets hue, bloom targets highlights.
        Coverage is preserved. Use rgb_split for fixed channel offsets.
        For chromatic_blur set red, green and blue sigma in short sides. For edge_glow
        set smooth, threshold, gain, radius, intensity and #RRGGBB tint.
        For find_edges and cartoon set smooth (short-side sigma), threshold and gain.
        Pixel sort orders contiguous visible runs above or at threshold (Rec.709 luma)
        along axis x or y. Use invert for descending order and mix for strength.
        Find Edges takes invert. Cartoon adds levels, ink and #RRGGBB tint. Emboss uses
        smooth, angle_deg, signed depth and color_mix. Scanlines uses period (pixels),
        phase (cycles), angle_deg and intensity. See animation_catalog.unified for bounds.
        For gradient_ramp choose linear or radial shape, start_color and end_color. Animate
        start_x, start_y, end_x, end_y as axis fractions. For four_color_gradient use color1
        through color4 with x1,y1 through x4,y4 and power (0.5–8). Grid and checkerboard share
        axis fractions center_x, center_y, cell_width and cell_height in short sides, and angle_deg clockwise.
        Grid paints color at line_width in short sides. Checkerboard alternates color1 and color2.
        Colors are fixed #RRGGBB. Fills replace RGB under existing alpha. Grid only paints lines.
        For light_leaks animate angle_deg (0 enters from left, 90 from top), reach (0–2 projected
        spans), softness and texture (0–1), intensity (0–8), scale (0.005–8 short sides), evolution
        (-10000 to 10000). Set fixed #RRGGBB tint and edge_tint, and unsigned 32-bit seed.
        For lens_flare animate center_x and center_y (-1 to 2), radius (0–2 short sides),
        intensity (0–8) and independent core, halo, ghost and streak gains (0–4). Animate
        ghost_distance (0–3 times center offset, reflected) and streak_length (0–3 widths
        per side). Use fixed tint #RRGGBB. No automatic source detection.
        For light_sweep animate position (-1 to 2, canvas spans 0 to 1) along angle_deg
        (0 moves right, 90 down). Width is full width in short sides (0–2). Softness (0–1)
        controls the fraction of each half fading to zero. Intensity (0–1) screens a fixed
        #RRGGBB tint. All five numeric fields accept curves. Constant position holds still.
        For light_rays cast highlights outward from center_x and center_y (0–1). Direct controls
        length (0–1 of radius), threshold (0–0.999 luma), intensity (0–8), decay (0–10) and both
        center coordinates accept curves. Optional fixed tint #RRGGBB. Alpha stays local.
        For chromatic_aberration use direct animated amount (-0.25 to 0.25, default 0.01) as a
        fraction of radius and center_x, center_y (0 to 1, default 0.5). Positive samples red
        toward the center and blue away from it. Green and coverage stay in place.
        For mesh_warp rows and columns count nodes (3–17, default 5). List only moved interior
        points with zero-based row and column and animated dx/dy as fractions of width/height.
        Positive moves right/down. Keep all cells convex and the perimeter fixed.
        Mesh interpolation defaults to bilinear. Use smooth for continuous slopes between cells.
        Reduce node offsets if smooth interpolation rejects a strong deformation.
        For polar_coordinates choose wrap (strip to disk) or unwrap (disk to strip).
        Animate amount 0–1, radius in short sides, rotation_deg clockwise from top and normalized
        center_x and center_y. Edge defaults to transparent, with mirror and repeat available.
        For bezier_warp each optional top/bottom/left/right side takes two animated x,y offsets
        from straight handles at thirds, in canvas fractions. Order left to right or top to bottom.
        Start with offsets around 0.05. Corners stay fixed. Excessive combined slopes fail.
        For corner_pin set top_left, top_right, bottom_right and bottom_left with animated x and y
        in canvas fractions (-4 to 5). Keep corners convex and clockwise at every frame.
        Unspecified corners stay at the canvas edges. Outside the projected layer is transparent.
        For optics_compensation choose mode fisheye or reverse. Animate fov_deg (0–160),
        normalized center_x and center_y and compensation (0–1). At 1 fisheye anchors the
        farthest corner. Reverse may sample off canvas. Edge defaults to mirror.
        For ripple animate amplitude, wavelength and radius in short sides, normalized center_x
        and center_y, and phase in cycles. Increase phase for outward travel, decrease for inward.
        For bulge animate strength (-0.95 to 0.95, positive magnifies, negative pinches),
        radius in short sides and normalized center_x and center_y. Zero radius is identity.
        For twirl animate clockwise angle_deg, radius in short sides, normalized center_x/y
        and falloff exponent (0.25–8). Larger exponents concentrate twist near the pivot.
        For wave_warp choose shape sine, triangle, square or sawtooth. Animate amplitude and
        wavelength in short sides, direction_deg clockwise from right and phase in cycles.
        Increasing phase advances the wave. Motion is perpendicular. Optional pin_edges as below.
        For turbulent_displace choose axis (both, x or y), signed animated amount in short sides
        and optional nested noise. pin_edges (0–0.5 short sides) fades motion to zero at the border.
        Use kind="fractal_noise" as a grayscale fill or compound_blur.blur_map. For displacement_map
        and track_matte supply noise={kind:"fractal_noise", seed:28} instead of asset_path. No file
        or start offset. Fixed seed, octaves (1–8) and persistence (0–1). Animate scale (short sides),
        offset_x/y (axis fractions), evolution, contrast and brightness with scalar curves.
        Noise is static unless animated. Red and luma use the primary field, green and blue independent
        fields. Local EditPlan only, without native AE, Fusion or CapCut export.
        For file displacement_map use asset_path (workspace PNG or video), start_frame (default 0),
        channel_x and channel_y (red and green by default, also blue or luma). Animate amount_x
        and amount_y independently in signed short sides [-1, 1], default 0.02 each. 128 is neutral,
        255 moves right/down, alpha attenuates offsets. Edge is mirror, repeat or transparent.
        One map frame per stack frame. No looping or native AE, Fusion or CapCut stack export.
        For motion_tile, set mode (mirror, repeat, transparent) and a nested transform.
        Set transition.post to an EffectStack to process the combined frame after cut or over.
        Camera shake accepts an optional uint32 seed for smooth random motion with cycles
        knot intervals per window. Omit seed for periodic motion.
        For camera_shake, use amplitude in short-side fractions, cycles per effect, direction_deg,
        rotation_deg, cross_ratio and decay (0 sustains). To start on a cut beat, use alignment="start"
        and place the shake in incoming.effects. The default edge mode is mirror.
        For transitions set plan.transition_fps equal to fps, zero-based after_clip, duration_frames and optional
        beat_time in original song seconds. Use cut for one visible layer or over for incoming
        over outgoing. Supply left_tail and right_head in output frames or explicitly choose
        shortage="hold". Inspect effect_review for actual holds and preview-relative review_seconds.

        For mode="over", choose blend_mode normal (default), screen, add, multiply, overlay,
        soft_light, difference, lighten or darken. For non-normal modes set blend_strength
        (0 normal to 1 full, scalar or curve) and blend_matrix (bt601 default or bt709).
        Optional wipe on over takes kind linear_wipe, radial_wipe, venetian_blinds, iris_wipe,
        block_dissolve, turbulent_noise, gradient_wipe or venetian_grid. Gradient source ramp
        uses normalized corners TL, TR, BL, BR. Source incoming uses its luma with blend_matrix.
        Venetian grid uses the blinds controls on both axes. See animation_catalog.unified.transition_over.
        Alternatively use surface on plain over without wipe, matte or light wrap. Choose
        mosaic_transition (size in short sides), card_flip or cube_rotation (perspective 0–1),
        or page_turn (curl and tilt in axis fractions). Turns support axis x or y, reverse and
        shade. For slide use mode push (default), cover, reveal, split_open, split_close or
        strips (strips count 2–128, default 6). Travel left (axis x) or up (y), optionally
        reverse. Surface and wipe share the optional visible-frame completion curve.
        Reverse flips reveal order. Feather is a fraction of the reveal field. Completion is
        an optional 0 to 1 curve from first to last visible frame. One frame selects incoming.
        Turbulent noise folds each octave and accepts nested noise settings inside a wipe.
        Optional light_wrap on over screens outgoing light onto the incoming alpha edge.
        Use radius (0–0.25 short sides) and intensity (0–4), both animated, and set blend_matrix.
        Optional track_matte on over gates incoming after its effects. For files set asset_path to a workspace
        PNG or video, mode alpha, alpha_inverted, luma or luma_inverted, and strength (0 bypass to
        1 full, scalar or curve). Video starts at start_frame (default 0), one picture per output
        frame with no looping. PNG holds. Alpha requires decoded transparency. Luma includes alpha.
        Blend strength does not fade in the incoming layer. Animate incoming opacity separately.
        Local limited-range SDR only, no native AE, Fusion or CapCut transition export.

        Use look_song and inspect_frames first. Set clip time_map.keyframes with clip-local
        at and video-relative source seconds. A lower source at the next key plays backward, an equal
        one holds. source_start and source_end stay the lowest and highest source. Place clips on the original music clock.
        Split shots at hard cuts. Keep dialogue at 1x. Per mapped clip choose interpolation
        off (default), rife (continuous), film (nearest eighth), or auto (prefer RIFE).
        Use matching SDR YUV420P source sizes. Inspect output and mapped_decisions.
        """
        from clipflow.editing.project.time_map_render import render_time_map as render

        return await run_sync(render, jobs.workspace, plan, width, height, fps)

    @server.tool(annotations=read, structured_output=False)
    async def inspect_frames(video: str, timestamps: list[float]):
        """Inspect 1–16 frames at video-relative times in seconds, or up to 96 as one small overview.

        Accepts source footage and rendered videos without indexing.
        Returns labelled JPEG sheets in the requested order.
        """
        result = await run_sync(media_tools.inspect_frames, jobs.workspace, video, timestamps)
        return with_sheets(result, "frames", "frame number and sampled video time")

    external_write = write.model_copy(update={"openWorldHint": True})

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
