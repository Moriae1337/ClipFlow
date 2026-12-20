---
name: clipflow-shot-emphasis
description: Choose and audition ClipFlow VFX, transforms, transitions and two-shot blends for a style or scene. Review framing, color, SAM 2.1 segmentation and RIFE or FILM motion. Skip audio-only and title-only changes.
---

# Compose around the subject

For a targeted request skip unrelated steps. Here `tool.action` means `tool(action="action", options={...})`.

For style-specific work, follow the [style index](../clipflow-editing/references/edit-styles.md) to the relevant technique. Reuse guidance already loaded. Skip retiming for locked cuts.

**Library First.** Before drawing or coding an effect, search `compose_layers.catalog` by visual intent. Audition the closest match against the clean shot at the moment it will appear. If the idea is a layer, inspect that layer in the comparison. A camera test alone cannot tell you how a graphic reads. Revisit the search if a new idea emerges during rendering. Reuse, adapt or combine what works. Keep the shot clean or make a custom version when it serves the scene better. Briefly explain the visible reason or what was missing.

1. **Pick an action.** Watch the approach, contact and response at 1×. Check boundaries and speech via `inspect_scene` and `review_edit.frames`. Use one continuous action without synced speech.
2. **Compare timing.** With supplied music, call `explore_motion.compare` with explicit `interpolation="rife"` or `"film"` when available. Compare 1×, plain slowdown and interpolation on the same accent. Respect locked timing and restrictions on new frames.
3. **Inspect and apply.** Check `mapped_decisions` and `motion_review` for generated frames. Reject doubled outlines or lost drawn holds. Try slowing the approach while preserving contact speed. Apply the winning timing via `plan_cut` retiming and recheck the next word.
4. **Segment for composition.** On full edits, pick a shot where separating the subject could direct attention. After retiming, use the rendered constant-rate picture. Call `compose_layers(action="masks", options={})`. Match source, frame grid and range in the result. Otherwise call `compose_layers.segment` on one shot only. Set absolute zero-based `start_frame` and `seed_frame`, plus the shot length in `duration_frames`. Choose a clear seed before occlusion with the full silhouette visible. Draw `box=[left,top,right,bottom]` in pixels. Use positive points on the subject and negative points on distractions.
5. **Check the silhouette.** Inspect `compose_layers.sequence` at the ends, fast movement and occlusions. Use `compose_layers.mask` for hair, hands and gaps. At first drift use `compose_layers.correct` and recheck the tail against the old version. Retrack after timing or framing changes.
6. **Compare locally.** Pin the reviewed version in `compose_layers.adjust`. For a bright background behind a face, try `mask={"mask_id":"lead","version":1,"invert":true}` with `grade={"exposure":-0.2}` over the tracked frames. Substitute the actual mask ID and version. Omit inversion for subject-only work. Compare with the original at speed. Repair mask edges or timing on halos or flicker. Report unavailable tracking.
7. **Grade.** Use [grade and transition examples](references/grade-and-join.md) for shot matching, mood or a join. Inspect timestamps, preview a local correction and check faces and shadows across cuts.
8. **Explore each scene.** Start with intent alone so assets and overlays remain visible. Use [effect exploration](references/effect-exploration.md) and `compose_layers.audition` to compare timing, motion and [layering](references/effect-exploration.md#two-images-one-idea). Check whether the eye still follows the subject. For requested effects, [tune the peak](references/transitions-and-vfx.md) and explain any remaining trade-off.
9. **Verify.** Check mask edges across the final shot and the first unaffected frame. Review motion at speed in the final export. Report missing playback or interpolation.
