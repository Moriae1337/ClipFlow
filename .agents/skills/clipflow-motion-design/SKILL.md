---
name: clipflow-motion-design
description: Use ClipFlow MCP to create, inspect, preview, revise or integrate editable graphics, including Blender scenes, HyperFrames titles and animated overlays. Skip audio-only work and routine cuts.
---

# Motion graphics in ClipFlow

Check the connected tools and `get_capabilities` for the requested engine.
Use live schemas for arguments. A configured executable still needs a successful run.

## Choose the smallest change

- **Layer only.** For placement, trim or opacity, find the layer with
  `inspect_composition` and use `update_layer` on that composition. Omit
  unchanged controls. Keep the source. Skip graphics work for audio-only changes.
- **Existing artwork.** Use `inspect_graphics_source` with media alone or
  one composition/plan plus layer ID. Read the engine, entrypoint and saved
  parameters. The source ID can differ from the layer ID. Check for a newer
  hand-edited file before regenerating.
- **New or revised scene.** Read only the relevant handoff for
  [Blender](references/blender.md) or [HyperFrames](references/hyperframes.md).
  For retimed layers, consult [Synchronization](references/synchronization.md).

## Keep rendering separate from editing

Only execute trusted scenes through client confirmation. On cancellation
stop. If inputs changed, review the new inputs before requesting fresh approval.

A successful render returns media and leaves the edit untouched. For a
preview-only request, stop at the preview. When placement is requested,
use `add_overlay` for a new layer or `replace_layer_source` for an existing
one. Keep the previous revision and use the **returned** document for checks.
Verify the same project moment with `preview_composition` for a composition
or the project workflow for a plan. Count time from zero in the returned
preview. Report what was checked and what remains unverified.
