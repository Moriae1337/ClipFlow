# Python examples

Run the script from the project root with `import clipflow as cf`. Save the script in
`output/work/<edit-name>/`. See the [complete example](../../clipflow-picture/SKILL.md#5-effects)
and [rendering guide](../../clipflow-performance/references/python-rendering.md).

## Edit a cut

- Use `edit = cf.Edit(fps=30)` with the actual output rate.
  `edit.render(draw, frames=total, output=video, audio=mix)` writes the video.
  Omit `audio` for a silent cut. Keep the script, helpers and media for revisions.
- Use `ws = edit.workspace` in the script or `ws = cf.open_workspace()` for a standalone measurement.
  For source times in seconds, try `cf.analyze_color(ws, "shot.mp4", [0.5])`.
- After MCP segmentation, stream `cf.mask_frames(ws, mask_id)` or select frames with
  `cf.mask_frames(ws, mask_id, frames=[3, 5])`. Count from frame zero of the video passed to
  `segment`. Apply each mask with `cf.fx.blend(before, after, mask)` and check edges in motion.
- List picture effects with `print(cf.effect_index())`. Use `cf.fx` on BGR images,
  `cf.sfx` for new sounds and `cf.afx` on existing audio. See [sound design](../../clipflow-sound-design/SKILL.md).
- Get the output size and rate with `cf.frame_format(ws, "main.mp4")`. It returns `width`, `height` and `fps`
  from the user's pick in Live, their defaults or the footage. Follow the brief if it names others.

## Review and deliver

Verify the export. For Live feedback, call MCP
`review_edit(action="workflow", options={"op":"publish","video":"output/work/edit/cut.mp4","why":"Tightened intro"})`.
Deliver the verified file directly or use `cf.deliver(ws, "output/work/edit/cut.mp4", "edit.mp4")`.

## Reuse in the Library

Search first. Review source code before running it. Save reusable components in the project with a preview and searchable metadata.
Use the offer from `review_edit.workflow` with `op="publish"` or call `op="offer"` for a standalone preview.
Show the numbered choices once. Wait for the user, then call `op="library"` with the returned `offer_id`
and their `selection` of `"all"`, item numbers like `[1, 3]` or `"skip"`. Verify discovery after sharing.

- Find media with MCP `edit_visuals.catalog` and sounds with `prepare_audio.search`.
- Save a transparent MOV with `cf.library.save_graphics_overlay`.
- Keep sounds and audio processors as described in [sound design](../../clipflow-sound-design/SKILL.md#processing).
- Save a picture effect with `cf.library.CustomVFXLibrary().save` locally.
- To share a style, follow [Save a style](../../clipflow-styles/SKILL.md#save-a-style).
