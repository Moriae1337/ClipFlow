---
name: clipflow-motion-design
description: Create, inspect, revise or place editable graphics in ClipFlow, including Blender, HyperFrames, typography and animated overlays. Skip footage retiming and audio-only work.
---

# Place graphics without hiding the action

Here `tool.action` means `tool(action="action", options={...})`.

1. **Inspect.** Use `compose_layers.inspect` for the current layer. Check the moving subject, captions and empty space throughout the intended interval.
2. **Choose the smallest change.** For placement or timing use `compose_layers.update` and preserve the source. For wording or artwork locate the [editable source](references/editability.md) via `design_graphics.inspect`. Keep approved timing and sound.
   When an audition matches the motion, check its controls before rebuilding. If they fit the brief, copy the library scene with `compose_layers.overlay_source` and try `design_graphics.revise` on the returned media for HyperFrames or Blender. Check fit and timing on the shot.
3. **Choose a renderer for new work.** Use [built-in type](references/typography.md) for simple text, [HyperFrames](references/hyperframes.md) for timed layouts or [Blender](references/blender.md) for depth, occlusion and perspective. Check `project_context` for dependencies.
4. **Render and place.** For trusted scenes use `design_graphics.render` with client confirmation. Stop on cancellation. For preview only, stop before placement. Otherwise add or replace the asset via `compose_layers`.
5. **Verify.** Preview the latest composition. Check [attention](references/direction.md), [timing](references/synchronization.md) and readability against the brightest frame. Use `export_edit.timeline` for layered delivery and [review](references/review.md) the exported sound and picture.

For simulated motion see [procedural motion](references/procedural.md).
