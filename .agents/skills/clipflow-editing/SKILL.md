---
name: clipflow-editing
description: Choose an edit style and shots, shape the story and review a complete ClipFlow edit, AMV or highlight reel. Use the relevant specialist for an isolated fix.
---

# Assemble and verify the edit

For advice only, stop at the plan. For a targeted fix, open the latest approved version and change only the requested element.

**Foundation.** Decide what changes, where to look and what to feel. Shape rhythm, framing and sound around the event. Let the reaction finish.

Use the [style index](references/edit-styles.md) to pitch distinct options, check unfamiliar trends or pair a cutting rhythm with a visual look. When an effect competes with the subject, suggest a specific adjustment that preserves its purpose.

1. **Find the change.** Inspect a source range with `inspect_scene`, then open promising shot IDs. Pick a setup, turning point and consequence. Keep a continuous take if it already carries all three.
2. **Choose the accent.** For supplied music, use `inspect_music`. Compare a cut on the accent with a gesture or reaction landing inside the shot. Check what gives away the outcome first.
3. **Build a draft.** For music-driven edits use `plan_cut` with `trial_chapter`, pass its plan to `check_cut`, resolve problems and call `preview_edit`. Follow [handoff](references/handoff.md) for clocks and revisions. For other edits use the relevant direct operation.
4. **Finish the draft.** Run [sound](../clipflow-sound-design/SKILL.md) and [motion and color](../clipflow-shot-emphasis/SKILL.md) on full edits. For titles or overlays use [graphics](../clipflow-motion-design/SKILL.md). Preserve the latest mix.
5. **Verify delivery.** Use `review_edit` to check the opening, climax and ending. Revise the weakest passage. Use `export_edit` and check the actual file with sound. Report the editable source and any gaps.

If stuck, open one relevant guide for [story](references/story-and-rhythm.md), [reaction](references/emotional-editing.md), [motif](references/associative-montage.md), [movement](references/continuity-and-attention.md), [rhythm](references/musical-montage.md) or [finishing](references/creative-finishing.md).
