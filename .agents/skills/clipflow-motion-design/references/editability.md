# Editable graphics

## Locate the change

Inspect the saved source and requesting layer. A graphics source ID and
a layer ID can differ. Check which document the operation accepts.
For placement, stacking, masks or overall opacity, edit the layer when
supported. For the path of a spark inside the artwork, edit its scene.
Leave an approved shot alone if the request affects only audio.

Use an existing control only if it drives the requested behavior. A new
name in JSON cannot create a missing simulation. For a source change,
copy the editable scene and its dependencies, preserve the published
revision and change the smallest relevant part. Keep the source, assets,
engine version, parameter values and output associated.

## Design controls around likely revisions

Expose meaningful choices such as copy, palette, event time or seed.
Indicate units, ranges and what moves together. Preserve compatible
names across revisions. Avoid one control per implementation detail.
Change one control at a time and verify its visible effect and invariants.

For a color-only revision compare trajectories and timing. For new text
check layout, reading time and any stagger. When updating a nested value,
check whether the operation replaces the entire parent object. Merge
unchanged siblings before sending a complete replacement.

## Return to the edit

Review the candidate before changing the layer. Check duration, size,
rate and transparency against the original. Preserve layer identity,
masks, keyframes, effects, timing and blend. A retained mask can still be
misaligned with new artwork. Check it over moving frames. Accept alpha
loss only for an intentional opaque replacement. Keep the earlier media
and project so a rollback can restore both. Explain what remains editable
when handing off a flattened file.
