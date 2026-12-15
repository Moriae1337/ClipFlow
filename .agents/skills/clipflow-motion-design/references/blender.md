# Native scenes and revisions

## Choose what to edit

- For placement, overall opacity or duration on the timeline, keep the
  rendered layer. If the brief only changes another track, leave the
  Blender scene alone.
- If the saved recipe already controls the change, inspect its parameters.
  Try the change by media or layer in a preview. Preserve nested siblings
  when replacing a whole list or dictionary. Compare identical frames
  before publishing a new revision and explicitly swapping the layer.
- If the user changed a file in Blender, use that file as the starting
  point. Regenerating from the old script can discard manual work.
  Inspect the object and its material by name, then edit a separate draft.
  Confirm that the expected object changed and that the camera, unrelated
  materials and timing survived. Keep the original available.
- For an imported asset, inspect names after import. Blender may have
  renamed duplicates. A linked texture controls the visible color even
  when the underlying base color value changes. Inspect the node connection
  before choosing a material edit. Keep external dependencies available.

## Choose evidence

For a moving highlight, the middle of the shot can miss its crossing.
Look for a light action or timeline marker and sample the middle of that
action with neighboring frames. Confirm the crossing visually. A keyframe
can mark a setup or recovery instead of the desired peak. If the event
is tied to a project cue, convert to local time first.

Use camera bounds as a warning. A projected box inside the frame can
still be hidden behind another object. Judge visibility in the composited
view and inspect fine edges at delivery resolution. For motion with
history, follow [Procedural motion](procedural.md) before comparing
directly sampled frames with a continuous render.

Use cached previews only for repeatable scenes with declared inputs.
Check the connected server's tools and [Blender handoff](../../../../docs/blender.md)
for the current workflow and limits.
