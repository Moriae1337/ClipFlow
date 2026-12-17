---
name: clipflow-shot-emphasis
description: Judge action timing, slow motion, RIFE or FILM, subject emphasis, masks and color continuity in ClipFlow footage. Skip audio-only and title-only changes.
---

# Make the important moment readable

Watch the approach, event and response at 1×. Identify the first frame where the viewer can understand the change. Preserve deliberate holds, lighting and a clean natural pace. For a quick reveal, consider cutting in earlier before changing speed.

Use `project_context` for local dependencies. Below, `tool.action` denotes a tool with that action and its fields inside `options`.

## Decide what the extra time should buy

- **Suspense.** If viewers miss the decision, hold the last uncertain expression or stretch the approach. Check that a reflection, sound or interpolated frame does not reveal the outcome early.
- **Force.** Compare a longer buildup with a fast contact against slowing the whole action. Keep the recoil visible. If the result feels weightless, restore contact speed before adding a stronger sound.
- **Relief or grief.** Try holding the first change after the event, such as a shoulder dropping. On drawn footage, preserve a sharp single exposure and a deliberate still hold. Compare with the uninterrupted take. Borrow time only where it costs no locked word or meaningful reaction.

## When the viewer needs more time

- Inspect the shot by ID with `inspect_scene`. Check boundaries, duplicate frames and lines. Use `explore_motion.inspect` for local peaks, then `review_edit.frames` for the frames around contact. A peak can be a camera move.
- For an expression, handoff or reveal that passes too quickly, compare the same uninterrupted action in context. When a track is available, try `explore_motion(action="compare", options={"video":video,"start":a,"end":b,"audio":track,"music_start":cue,"speed":0.5,"interpolation":"auto"})`. Keep speech at 1×. Respect locked timing and use off if new frames are prohibited. For a targeted fix, leave unrelated clear motion alone. For a full edit, run the MCP motion comparison on a suitable action.
- Inspect `mapped_decisions` and `motion_review`. Check adjacent frames for early reveals, doubled outlines, bent edges and lost drawn holds. A requested engine may have emitted no interpolated frames. Preserve a sharp contact by stretching the approach instead. Check which shot loses time and where the next word lands.
- Carry a chosen speed into `plan_cut` via `timing={"retiming":[{"clip":0,"speed":0.5,"interpolation":"rife"}]}` using the actual winning settings. Retiming replaces inherited rates. Check the new trial and audio. An isolated motion preview does not update the edit.

## When timing is right but attention drifts

For full edits, follow [transitions and effects](references/transitions-and-vfx.md) for grading, motivated transitions and local effect trials.

- **Across a cut.** Follow the viewer’s last point of attention. For continuity, place the new subject near it. To make a discovery feel delayed, let a glance or movement lead across the frame. Check the full path before cropping. Preserve a motivated change in light between spaces.
- **Whole shot.** Compare `compose_layers.color` on both sides. For lost shadow detail try lifting the lower curve while anchoring black and highlights. Preview a grade on tagged footage. Use `compose_layers.adjust` over the affected interval. Report assumed BT.709.
- **One subject.** Try existing masks with `compose_layers.masks`. For new tracking seed `segment` on a clear silhouette, check `mask` at occlusions and `correct` at first drift. Invert for a background adjustment. Keep context readable.
- Fix timing before tracking. Track the rendered frame grid, including new frames. Check the first unaffected frame and preserved sound in the resulting composition.
