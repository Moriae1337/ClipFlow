---
name: clipflow-shot-emphasis
description: Use during ClipFlow montage planning and picture review for rushed or uneven action, competing subjects, lost shadow detail, distracting color shifts or a background treatment. Skip audio-only edits.
---

# Review what draws the eye

Use the brief and pictures at the approach, overlap and exit. Treat
`picture_review` as leads. Keep deliberate holds, intentional lighting
and natural pace when the action reads clearly.

- **A step jumps.** Inspect consecutive frames and check `shot_cues` on
  the source. Trim stray frames and split hard cuts first. Keep synced
  speech at 1×. For continuous action in a chapter, compare `try_cut`
  retiming with explicit rife at the chosen speed, retaining other
  overrides. For a separate `render_time_map` compare off and rife with
  identical keys. Check `mapped_decisions.rife`, then `motion_review` and
  adjacent pictures for doubled faces, bent lines or a held last step.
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
