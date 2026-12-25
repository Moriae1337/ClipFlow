# HyperFrames through ClipFlow MCP

## Check the environment

Check `project_context` for HyperFrames. If configuration is missing,
report the named server setting. The server needs both Node and the CLI.
See [local setup and revision examples](../../../../docs/hyperframes.md).
Configured paths alone do not verify browser startup.

## Prepare a source

Use a dedicated workspace folder with a trusted `index.html`. Declare
local scripts, fonts, images and nested scenes relative to that folder.
Only declared files are staged. Keep the workspace root private. Client
confirmation and input hashing do not isolate JavaScript or cover remote files.

Bind each editable parameter to a scene variable. Check that the intended
child receives the value. Match the composition ID and registered timeline
key so a seek evaluates the right scene. Check the installed CLI's structured
validation findings before requesting a costly render.

## Render or revise

- **First render.** Call `design_graphics.render` for a transparent overlay using
  the actual dimensions, rational frame rate, frame count and all editable
  controls. Use lossless for exact overlay comparisons.
- **Full frame.** For a finished picture instead of an overlay, give the scene
  an opaque background and set `require_transparency=false`. Use the returned
  MOV as a normal clip.
- **Parameter change.** Call `design_graphics.inspect`, then
  `design_graphics.revise` with the same locator and changed top-level keys.
  Send a complete nested value when changing one of its fields.
- **New control or broken binding.** Copy the source and dependencies,
  fix the scene and publish a new source. Adding a JSON key alone cannot
  change the drawing.
- **Review.** The current `design_graphics.preview` tool accepts Blender scenes.
  For a HyperFrames preview-only request, report the limitation unless an approved preview is available. For an approved MOV render, inspect
  the returned media with `review_edit.frames` before changing the layer.
  If the result is opaque, check the scene background and export settings.
  Keep the original layer until the candidate passes review.
