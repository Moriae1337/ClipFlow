# Blender through ClipFlow MCP

## Pick the source of truth

- **Repeated native edits or motion review.** If the connected server offers
  `open_blender_session`, open the trusted working copy. Reuse its ID with
  `blender_session_step` for inspection, edits, PNGs and silent MP4 drafts.
  Compare matching frames and watch the interval before publishing. Keep the
  latest edit's checkpoint and render arguments. Call `close_blender_session`
  when done. A new recipe can [save a full-size preview checkpoint](../../../../docs/blender.md#iterate-in-one-live-process)
  to start this workflow before rendering a movie. For a placement-only
  change, leave the scene alone.

- **Saved parameter.** Inspect the graphics source. Pass the same media or
  layer locator and proposed changes to `preview_graphics`. The server
  inherits dimensions, duration and assets. After review, send the same
  changes to `rerender_graphics` if a new MOV is wanted. Both run the saved
  recipe. Only existing top-level keys can change. Preserve omitted siblings
  inside any replacement list or object, including the draft's `changes` list.
- **Manual edits or a control missing from the recipe.** Inspect the actual
  working file with `inspect_blender_scene`. Using the old layer locator
  opens its published scene and can miss later work. Search by name or type,
  follow `next_offset` and use exact object names. Use `edit_blender_scene`
  for a separate draft. Supply a frame for keyed changes. Pass the returned
  `preview_args` to `preview_graphics` and `render_args` to `render_graphics`.
  This creates a new source. Retain the working file and old layer.
- **Imports.** Use workspace paths for models, textures and environments.
  Imports precede changes. Inspect the draft for renamed objects and missing
  links. Keep dependent files available even when the main asset is present.

## Write a recipe only when needed

Use the [scene.py delivery example](../../../../docs/blender.md#prepare-a-scene).
Keep the script in a dedicated workspace folder. Declare its other inputs
relative to that folder. ClipFlow stages only declared files. Read controls
from the supplied JSON, resolve assets beside the staged script and write
to the supplied output directory. Expose only controls the script reads.

Preview must honor requested frame numbers and scale. Frame 52 writes
`frames/frame_000052.png` even when it is the only sample. Final writes
`scene.blend` and consecutive PNGs starting at 1. Keep the same scene logic,
seed, camera and exact frame rate. Select Blender explicitly for the first
render. For a full-frame opaque scene disable the transparency requirement.

## Choose frames and recover

For matching rates, untrimmed forward 1× playback, Blender frame =
project frame − layer start + 1. A layer starting at 48 reaches Blender
frame 25 at project frame 72. Account for trims and remapping before adding
one. Use inspection's suggested frames for markers and short actions.
Confirm visibility in the composition. Bounds alone cannot prove it.

- **No draft shortcuts.** Read inspection warnings. Check the camera,
  missing files, frame range, step, rate, border and multiview settings.
- **No visible pixels.** Include a visible frame if the selection falls
  entirely inside a transparent hold. Keep intentional blank frames.
- **Missing inline image.** Match `inline_frames` to the returned paths.
  A path or a successful validation alone cannot establish the visual result.
- **Repeated request.** Opt into `use_cache` from the first call only for
  deterministic, fully declared inputs. Confirmation still applies. Restart
  clears the session index. Bypass reuse after external changes.
