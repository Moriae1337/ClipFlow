# Editable Motion Graphics

## Choose the smallest sufficient edit

- Edit placement, layer transforms, masks and blending
  through ClipFlow when appropriate.
- Use existing scene parameters for supported creative changes.
- Edit the source scene when the requested behavior is
  unavailable through existing controls.
- Preserve unrelated creative and editorial decisions.

## Design reusable controls

- Expose controls that support meaningful creative revisions.
- Consider content, typography, appearance, motion, timing,
  camera, lighting and simulation where relevant.
- Give controls clear names, sensible defaults and units.
- Define useful value ranges and dependencies where applicable.
- Connect every exposed control to actual scene behavior.
- Avoid exposing implementation details without a creative use.
- Preserve existing parameter names and semantics across
  compatible revisions.

## Preserve procedural behavior

- Make procedural animation reproducible when revisiting a frame.
- Preserve random seeds across unrelated revisions.
- Allow intentional variation when requested.
- Avoid changing unrelated motion when editing appearance.
- Check simulation behavior after timing or geometry changes.

## Preserve the source

- Keep editable source files, local assets and dependencies
  alongside the graphics revision.
- Preserve the engine and version information.
- Keep the rendered media and its source record associated.
- Preserve the previous revision before changing source files.
- Avoid modifying published revision files in place.

## Revise existing graphics

- Inspect the graphics source and available parameters first.
- Distinguish graphics source identity from layer identity.
- Apply only the requested parameter changes.
- Preserve omitted parameters and unrelated nested values.
- Check the active renderer's parameter update semantics.
- Create a separate working copy for source-level changes.
- Explain when a requested change requires new source logic.

## Preserve the edit

- Retain layer identity, timing, masks, keyframes, effects,
  blending and composition structure.
- Check source dimensions, frame rate, duration and alpha.
- Review the candidate before replacing the layer source.
- Preserve prior media and project revisions for recovery.
- Allow alpha loss only for an intentional opaque replacement.

## Verify the revision

- Compare the original and revised graphics at matching times.
- Confirm the requested change is visible.
- Check that unrelated controls retain their intended behavior.
- Check text layout, clipping and alignment after content changes.
- Check timing and synchronization after motion changes.
- Verify that the saved source remains available for editing.
- Report remaining limitations and unverified behavior.
