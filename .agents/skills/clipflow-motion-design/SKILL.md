---
name: clipflow-motion-design
description: Motion design in ClipFlow - titles, captions, logos, charts, backgrounds and other 2D animation with HyperFrames, 3D with Blender, and placing or changing them in a video. Use whenever an edit needs graphics.
---

# Motion design

Decide what the graphic says, where it stands in the frame, when it appears and when it leaves.

## 1. HyperFrames

Make titles, captions, logos, charts, interfaces, backgrounds and other 2D animation in HyperFrames, over the video or full frame. Run its commands with the `command` from `project_context` under `features.hyperframes`.

1. **Find a ready one:** search saved graphics in `compose_layers.catalog` and ready blocks with `hyperframes catalog`. Add a block with `hyperframes add`.
2. **Or make your own:** start from `clipflow.sdk.create_graphics_scene`, passing `gsap` from the same place, and write the animation in HTML, CSS and GSAP. Turn text, colors and timing into parameters.
3. **Check:** `hyperframes check` finds errors, `hyperframes snapshot` shows frames.
4. **Render:** `design_graphics.render`. For a full frame set `require_transparency=false`.

## 2. Blender

Make 3D objects and text, depth, camera flights, real light, materials and physics in Blender.

1. **Build the scene:** start from `clipflow.sdk.create_graphics_scene` and write objects, materials, light, camera and movement in `scene.py`. Keep models and textures in the scene folder.
2. **Look:** `design_graphics.preview` shows chosen frames. To see movement, open the scene with `design_graphics.open` and make a video draft with `design_graphics.step`.
3. **Change:** `design_graphics.edit` changes objects, text, light and camera in a finished `.blend`.
4. **Render:** `design_graphics.render`. Use Cycles without denoising, which is slow here. If you see noise, raise the samples.

## 3. In the video

Place the graphic with `compose_layers.add`, behind an object with a mask or with a `blend_mode`. Change its parameters with `design_graphics.revise`. Keep a good one for later edits with `compose_layers.save_graphics`.

## 4. Check

Look at its entrance, middle and exit in the video with `review_edit.frames`.

If a draft renders slowly, [time the busiest frames](../clipflow-picture/references/performance.md) before reducing detail or samples.

## Pitfalls

- A render asks for confirmation. If it is cancelled, tell the user.
- The size, frame rate and length of the scene must match the call.
- `design_graphics.open` needs a `.blend`. Let `scene.py` save `scene.blend` to the output folder in preview mode too.
- A frame must depend only on time. Give randomness a fixed seed.

## Beyond this guide

This guide is a starting point, not a limit. Invent your own styles, movements and techniques.
