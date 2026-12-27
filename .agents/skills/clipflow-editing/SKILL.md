---
name: clipflow-editing
description: Plan, assemble and review complete ClipFlow edits, AMVs, trailers and highlight reels. Use the relevant specialist for isolated changes.
---

# Editing

For advice, stop at the plan. Preserve approved decisions across revisions.
For every full edit, use `clipflow-sound-design` from source exploration
and `clipflow-picture` for visual finishing. Use `clipflow-styles` for
references or saved styles and `clipflow-motion-design` for graphics.
For slow renders or incremental redraws, use [clipflow-performance](../clipflow-performance/SKILL.md).

## Explore

Narrow long sources with `inspect_scene` and open promising shot IDs.
Check dialogue, scene sound and alternate shots. For supplied music,
inspect the track with `inspect_music` before planning.

## First cut

Set the sequence, dialogue and major timing decisions before finishing.
For music-driven edits:

- Build each chapter with `plan_cut` and zero-based `trial_chapter`.
  Pass earlier trial paths through `previous` in order.
- Use `timing.cut_times` for fixed boundaries and `timing.events` to
  align an action in source seconds with a target in song seconds.
  Subtract the first included chapter's song start for preview time.
- Resolve `check_cut` issues, then assemble with `preview_edit`.

When you already know every cut time, as when following a reference or a
style, put all shots into one `explore_motion.render` plan. The picture
skill has a working example with speed, crop, camera and effects.

For other workflows use the appropriate direct operation.

## Motion and texture accents

Use VFX and SFX. Time accents to the music and action.

Visual accents include:

- slow motion, with interpolated frames where it stutters
- reverse, or a move that goes forward and returns
- one-frame inserts and flashes
- flicker
- grain or noise

Vary the accents between passages and follow the reference style.
`clipflow-picture` has the calls.

## Refine and deliver

Review picture and sound with `review_edit`. Compare alternatives for
the weakest passage. Keep a continuous take if it already works.
Recheck speech and action sync after timing or composition changes.

Preflight the cut with `export_edit` and the approved mix's `audio_lock`
before rendering. Verify picture and audio on the exported file.
Return the file and editable project. Report any unverified checks.
