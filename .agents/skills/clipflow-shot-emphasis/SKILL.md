---
name: clipflow-shot-emphasis
description: Use ClipFlow MCP when an action passes too quickly, a viewer should follow one moving subject in a busy shot, or a background treatment must spare the subject. Skip routine cuts, global looks and audio-only edits.
---

# Direct attention within a shot

Find the moment in `inspect_frames`. Check the approach, overlap and exit.
If the action already reads or the brief locks natural timing, keep the pace.
If the background explains the action, keep it legible.

- **Give movement time.** Split at cuts and keep synced dialogue at 1×.
  Use `shot_cues` to flag risky pairs. Compare `render_time_map` with the
  same keys and clip interpolation off versus rife when available. Map
  clip-local seconds to source seconds. Check `mapped_decisions.rife` for
  frames used, then `motion_review` and adjacent pictures for bent lines,
  doubled faces or a held last step. Shorten the stretch or keep the
  originals if the new frames damage the action.
- **Separate a subject.** Check `list_masks` and `get_capabilities`. Seed
  `segment_mask` on a clear silhouette inside one shot. Check `inspect_mask`
  overview and detail where another person crosses. Correct drift from the
  first bad frame with `correct_mask`. For background blur, use `add_overlay`
  with a synchronized copy, blur and an inverted source-time mask applied
  in canvas space after blur. Reduce blur if the silhouette grows a halo.
- **Both.** Approve timing first. Track the returned MP4 from its own
  frame zero, using the shot's actual output interval. Reuse that file
  for base and overlay. A mask from the original misses intermediate frames.
  Keep the time-map plan and the pinned `render_composition` recipe.

Compare the same interval and first unaffected frame. Preserve intended
audio. Report unobserved playback, edges or sync when evidence is limited.
