---
name: clipflow-shot-emphasis
description: Judge action timing, slow motion, RIFE or FILM, subject emphasis, masks and color continuity in ClipFlow footage. Skip audio-only and title-only changes.
---

# Make the important moment readable

Watch the approach, event and response at 1×. Identify the first frame where the viewer can understand the change. Preserve deliberate holds, lighting and a clean natural pace. For a quick reveal, consider cutting in earlier before changing speed.

Use `project_context` for local dependencies. For a full server use [equivalents](../clipflow-editing/references/full-server.md). Below, `tool.action` denotes a tool with that action and its fields inside `options`.

## When the viewer needs more time

- Inspect the shot by ID with `inspect_scene`. Check boundaries, duplicate frames and lines. Use `explore_motion.inspect` for local peaks, then `review_edit.frames` for the frames around contact. A peak can be a camera move.
- For an expression, handoff or reveal that passes too quickly, compare the same uninterrupted action in context. When a track is available, try `explore_motion(action="compare", options={"video":video,"start":a,"end":b,"audio":track,"music_start":cue,"speed":0.5,"interpolation":"auto"})`. Keep speech at 1×. Respect locked timing and use off if new frames are prohibited. Skip the trial if the source already reads clearly.
- Inspect `mapped_decisions` and `motion_review`. Check adjacent frames for early reveals, doubled outlines, bent edges and lost drawn holds. A requested engine may have emitted no interpolated frames. Preserve a sharp contact by stretching the approach instead. Check which shot loses time and where the next word lands.
- Carry a chosen speed into `plan_cut` via `timing={"retiming":[{"clip":0,"speed":0.5,"interpolation":"rife"}]}` using the actual winning settings. Retiming replaces inherited rates. Check the new trial and audio. An isolated motion preview does not update the edit.

## When timing is right but attention drifts

- **Whole shot.** Compare `compose_layers.color` on both sides. For lost shadow detail try lifting the lower curve while anchoring black and highlights. Preview a grade on tagged footage. Use `compose_layers.adjust` over the affected interval. Report assumed BT.709.
- **One subject.** Try existing masks with `compose_layers.masks`. For new tracking seed `segment` on a clear silhouette, check `mask` at occlusions and `correct` at first drift. Invert for a background adjustment. Keep context readable.
- Fix timing before tracking. Track the rendered frame grid, including new frames. Check the first unaffected frame and preserved sound in the resulting composition.
