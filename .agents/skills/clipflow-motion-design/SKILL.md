---
name: clipflow-motion-design
description: Create, inspect, revise or place motion design and graphics in ClipFlow, such as titles, logos, charts, explainers and overlays with HyperFrames, and 3D with Blender. Skip footage retiming and audio-only work.
---

# What needs to move?

Watch the subject through the cut. If an optional label repeats readable information or covers a reaction, leave it out. Keep approved timing and sound.

- **Whole graphic.** Inspect the layer with `compose_layers.inspect`. For position or a shift of the entire animation, use `compose_layers.update`. Keep the source.
- **Inside the graphic.** Inspect the source with `design_graphics.inspect`. For library artwork, copy it with `compose_layers.overlay_source` first. Revise bound controls with complete nested values. For hardcoded behavior, copy the scene and dependencies and edit the copy. When copy length changes, [keep the last word on cue](references/timing.md).
- **New scene.** Check `project_context`. Use [HyperFrames](references/hyperframes.md) for titles, charts and 2D overlays or full frames, [Blender](references/blender.md) for depth and physics. For trails or particles, [check random seeks](references/procedural.md).

**Preview only?** `design_graphics.preview` supports Blender. For HyperFrames use an existing approved preview or report the limitation. Stop before placement.

For delivery, render trusted scenes with confirmation. Stop on cancellation. Inspect the candidate before placing it with `compose_layers`. Preserve masks, keyframes and blend. Check readability over the brightest moving background and edges over light and dark. Review picture and sound after `export_edit.timeline`. State what you couldn't see or hear.
