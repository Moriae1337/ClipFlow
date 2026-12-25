---
name: clipflow-motion-design
description: Create, inspect, revise or place motion design and graphics in ClipFlow, such as titles, logos, charts, explainers and overlays with HyperFrames, and 3D with Blender. Skip footage retiming and audio-only work.
---

# Place graphics without hiding the action

Here `tool.action` means `tool(action="action", options={...})`.

1. **Inspect.** Use `compose_layers.inspect` for the current layer. Check the moving subject, captions and empty space throughout the intended interval.
2. **Choose the smallest change.** For placement or timing use `compose_layers.update` and preserve the source. For wording or artwork locate the [editable source](references/editability.md) via `design_graphics.inspect`. Keep approved timing and sound.
   When an audition matches the motion, check its controls before rebuilding. If they fit the brief, copy the library scene with `compose_layers.overlay_source` and try `design_graphics.revise` on the returned media for HyperFrames or Blender. Check fit and timing on the shot.
3. **Choose a renderer for new work.** Use [HyperFrames](references/hyperframes.md) for motion design, [text](references/typography.md), logos, charts and other 2D graphics, as an overlay or a full frame. Use [Blender](references/blender.md) for 3D: depth, occlusion, perspective and physics. Combine them when a 3D object needs flat text. Check `project_context` for dependencies. A picture drawn by your own Python script loses its editable text and layers, so keep that for an engine that is not configured or a cancelled render, and tell the user which one it was.
4. **Render and place.** For trusted scenes use `design_graphics.render` with client confirmation. On cancellation do not retry: say that the scene needs approval. For preview only, stop before placement. Otherwise add or replace the asset via `compose_layers`.
5. **Verify.** Preview the latest composition. Check [attention](references/direction.md), [timing](references/synchronization.md) and readability against the brightest frame. Use `export_edit.timeline` for layered delivery and [review](references/review.md) the exported sound and picture.

For simulated motion see [procedural motion](references/procedural.md).
