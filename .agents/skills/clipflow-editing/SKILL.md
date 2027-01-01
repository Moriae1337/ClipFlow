---
name: clipflow-editing
description: Plan, assemble and review complete ClipFlow edits, AMVs, trailers and highlight reels. Use the relevant specialist for isolated changes.
---

# Editing

Use MCP to search the Library, prepare media and collect Live feedback. For the cut, use a saved Python script with `import clipflow as cf`. See [Python examples](references/python.md).

For advice, stop at the plan. Preserve approved decisions across revisions.
Open `clipflow-sound-design` for audio decisions and `clipflow-picture`
for visual finishing when needed. Use `clipflow-styles` for
references or saved styles and `clipflow-motion-design` for graphics.
For WebGL, Three.js and GLSL canvas exports, see `cf.render_page`.
For slow renders or incremental redraws, use [clipflow-performance](../clipflow-performance/SKILL.md).

## Explore

Sample long sources with a local script, then inspect promising ranges frame by frame.
Check dialogue, scene sound and alternate shots.

## First cut

Set the sequence, dialogue and major timing decisions before finishing.
Reuse the current script or editable plan. For routine cuts, sync and
compositing, a script in `output/work/<edit-name>/` is enough. Use MCP for
interpolation, segmentation and stem separation.

For a single editable motion plan see `clipflow-picture`.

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

Check the export against the brief, especially cuts, speech and action sync,
and sound. Revise where a change helps, then recheck the affected passage
in context. Stop when the brief is met or further edits add no value.
Honor any passes the user explicitly requested.

Keep the script and its dependencies. Package reusable components locally before publishing.
Use the returned [Library offer](references/python.md#reuse-in-the-library) for sharing.
Verify the exported file. Publish Live revisions via `review_edit.workflow`
with op=publish, video and why. Deliver the verified MP4 directly or use
`cf.deliver(edit.workspace, video, filename)`. Report unverified checks.
