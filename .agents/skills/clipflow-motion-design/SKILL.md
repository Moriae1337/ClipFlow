---
name: clipflow-motion-design
description: Create, inspect, revise or place editable graphics in ClipFlow, including Blender, HyperFrames, typography and animated overlays. Skip footage retiming and audio-only work.
---

# Motion graphics in ClipFlow

Start with the requested change. Check the current composition, asset and dependencies before rendering. A configured engine still needs a successful run. Below, `tool.action` means a compact call with the named action and fields in `options`. For example, ask `project_context(guide_for="design_graphics", action="render")` for render fields.

## Make the graphic yield to the performance

Check where the eye should land when the text first becomes readable, at the emotional turn and as it leaves. A title can stay still while a face changes. If its entrance steals the reveal, test settling it earlier or waiting for the reaction to finish. Keep intentional overlap when the words deliver the surprise.

If a readable title covers a gesture, test a single stable placement in empty space across its entire lifetime. Preserve the existing typography and timing first. Check the subject’s path, captions, crop and the brightest background frame. Avoid making the viewer chase a moving label unless it identifies a moving subject.

## Revise the smallest useful element

- **Placement, opacity or trim.** Read the layer in `compose_layers.inspect`. To move it later, call `compose_layers(action="update", options={"composition":path,"layer_id":layer_id,"start_frame":old_start+delta})`. Check the new end fits. Omit unchanged fields. The adjust action creates an adjustment layer. Preserve the source and audio without running the scene again.
- **Existing artwork.** Locate the editable source with `design_graphics.inspect` using media alone or a composition or project plus layer ID. The source ID may differ. Check for a newer hand-edited file. Follow [editability](references/editability.md) for revisions.
- **New work.** Choose [direction](references/direction.md) and [typography](references/typography.md) to support the focal subject. Use [Blender](references/blender.md) for spatial scenes, [HyperFrames](references/hyperframes.md) for web compositions or built-in text and animation for smaller changes. For simulation or particle behavior see [procedural motion](references/procedural.md).
- **Timing.** Read [synchronization](references/synchronization.md) when a cue must land precisely. Project frame zero and Blender frame one may refer to the same image.

Run trusted Python or JavaScript only through the required client confirmation. Stop on cancellation. Recheck changed inputs before a new approval.

A render produces a resource. For preview only, stop there. For placement use `compose_layers.add` or `compose_layers.replace` and inspect the returned revision. Use `compose_layers.preview` for a composition and the matching project workflow for a plan. For delivery of the layered version use `export_edit.timeline` with the latest composition. [Review](references/review.md) the actual output, including preserved sound.
