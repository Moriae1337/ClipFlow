---
name: clipflow-shot-emphasis
description: Use during ClipFlow montage planning and picture review for action timing, emotional beats, uneven motion, competing subjects, lost shadow detail, distracting color shifts or a background treatment. Skip audio-only edits.
---

# Review what draws the eye

Use the brief and pictures at the approach, overlap and exit. Treat
`picture_review` as leads. Keep deliberate holds, intentional lighting
and natural pace when the action reads clearly.

- **Before fixing cuts**, what should viewers have time to see or feel?
  Check 1× through the next shot. Inspect adjacent frames to distinguish
  the first hint from the full reveal. In the plan, name the moment to
  protect and why to keep or change its pace. Could an earlier cut suffice?
  If a handoff, expression or musical pause could use more time, compare
  a short slowdown with 1× in context. Try stretching the windup and
  returning to full speed at contact when a slower hit loses force.
  Check what loses time, the next accent and sound cues. Keep synced
  speech at 1×. Respect restrictions on timing and new frames.
- **At the chosen pace**, keep deliberate steps and holds. If continuous
  motion looks uneven and synthesis is allowed, verify shot boundaries
  first. Compare off with available RIFE or FILM on identical keys within
  one shot. Check emitted counts in `mapped_decisions`, then `motion_review`
  and adjacent frames for early reveals, doubled edges or bent lines.
- **The whole shot feels off.** Compare `analyze_color` and pictures on
  both sides. For buried detail lift the lower master curve while anchoring
  black and bright tones. Compare `preview_grade` on tagged material.
  Keep the correction editable with `add_adjustment` grade on the affected
  frames. Report assumed BT.709. Skip tracking for a whole-shot correction.
- **One subject gets lost.** Check `list_masks` and `get_capabilities`.
  Seed `segment_mask` on a clear silhouette. Review `inspect_mask` where
  fingers, hair or another person cross. Use `correct_mask` at first drift.
  Use one `add_adjustment` on the base video with the composition-clock
  mask. For a busy background invert the mask and try reducing saturation.
  This needs no duplicate overlay. Keep contextual details readable.
- **Combined edit.** Set timing first. Track the rendered file on its new
  frame grid, using the actual shot interval. A source mask misses
  intermediate frames. Keep the timing plan and pinned composition.

Check the same interval and first unaffected frame in `render_composition`.
Preserve audio. Report any unverified playback, edge or sync checks.
