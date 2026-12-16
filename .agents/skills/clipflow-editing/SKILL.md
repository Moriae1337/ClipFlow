---
name: clipflow-editing
description: Plan, assemble, revise and review video edits in ClipFlow, including montages, highlight reels and AMVs. For a single audio, graphics or pacing fix use the matching specialist.
---

# Cut a story in ClipFlow

Identify the moment the viewer should remember, the delivery request and what must stay untouched. Resume an existing edit at its latest verified revision. For advice or analysis, stop before changing media.

Check the connected tool list. Use ClipFlow before writing replacement scripts. On the compact server, `project_context()` checks capabilities. For an unfamiliar action ask `project_context(guide_for="design_sound", action="compare")` and pass action fields inside `options`. With only the full server, use the [operation map](references/full-server.md). A disconnected server is a capability gap.

## Choose evidence before cuts

- Use `inspect_scene` over a range, then by `shot` ID for each proposed moment. Compare the approach, change and reaction. Check actual motion and sound where sampled frames leave ambiguity. A transcript alone cannot locate a speaking mouth.
- For a supplied track, use `inspect_music` for structure and a short range for accents. Try an alternative cut where the gesture or phrase completes. For movement that needs room, use [shot emphasis](../clipflow-shot-emphasis/SKILL.md) and `explore_motion`. Preserve deliberate pauses and speed restrictions.
- Build `plan_cut` from observed actions. Request a trial with `trial_chapter`, review its `plan` through `check_cut`. Follow [the handoff](references/handoff.md) for clocks, revisions, dialogue and multi-chapter edits. Without a track, keep the source soundtrack or silence and use an appropriate direct operation.

## Finish only what the brief needs

- For audible scenes, read [sound design](../clipflow-sound-design/SKILL.md). Account for dialogue and ambience, compare competing voices with `prepare_audio`, and audition plausible missing cues with `design_sound`. Keep a clean source or silence when it serves the scene.
- Render checked trials with `preview_edit`. This operation takes trial paths only. Use `review_edit` on the actual result. If revising its mix, start `mix_audio` from the completed cut and keep the reviewed lock.
- For titles, 3D or layers, use [motion design](../clipflow-motion-design/SKILL.md). `design_graphics` makes assets. `compose_layers` places them.
- Use `export_edit` for the selected project or composition. Check the delivered file at transitions, visible speech and the ending. Report the output, editable source and any limits on playback or verification.
