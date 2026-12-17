---
name: clipflow-shot-emphasis
description: Judge action timing, slow motion, RIFE or FILM, subject emphasis, masks, color grading, transitions and color continuity in ClipFlow footage. Skip audio-only and title-only changes.
---

# Shape motion and color

For a targeted request skip unrelated steps. Here `tool.action` means `tool(action="action", options={...})`.

1. **Pick an action.** Watch the approach, contact and response at 1×. Check boundaries and speech via `inspect_scene` and `review_edit.frames`. Use one continuous action without synced speech.
2. **Compare timing.** With supplied music, call `explore_motion.compare` with explicit `interpolation="rife"` or `"film"` when available. Compare 1×, plain slowdown and interpolation on the same accent. Respect locked timing and restrictions on new frames.
3. **Inspect and apply.** Check `mapped_decisions` and `motion_review` for generated frames. Reject doubled outlines or lost drawn holds. Try slowing the approach while preserving contact speed. Apply the winning timing via `plan_cut` retiming and recheck the next word.
4. **Grade.** Use [grade and transition examples](references/grade-and-join.md) for shot matching, mood or a join. Inspect timestamps, preview a local correction and check faces and shadows across cuts.
5. **Test a visual accent.** Compare a straight cut with a [fitted transition](references/grade-and-join.md#join-two-shots) or a [local effect](references/transitions-and-vfx.md). Inspect the first and last affected frames. Keep the clean cut if the treatment hides the action.
6. **Verify.** Review motion at speed in the final export. Report missing playback or interpolation.
