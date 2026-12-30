---
name: clipflow-performance
description: Write efficient ClipFlow effects, procedural graphics and Python SFX generators. Use for slow renders, benchmarks and incremental redraws. Skip routine editing and playback speed changes.
---

# Render performance

Time the same busy passage before and after one change. Keep the engine, output settings and seeds fixed. Keep the original if the gain disappears on repeat or the result changes.

- **Basic effects.** `from clipflow.sdk import fx` gives ten fast ones for frame scripts: `transform`, `shake`, `blur`, `motion_blur`, `radial_blur`, `glow`, `rgb_split`, `grade`, `grain`, `displace`. Combine them before writing your own, and limit any of them to an object with `fx.blend(before, after, mask)`.
- **New effects.** Write a function in the same form: BGR uint8 in, a new BGR uint8 picture out, `frame` for movement, sizes as fractions of the short side. Compute soft things on a small picture, cache noise, and prefer OpenCV calls or Numba to pixel loops. Aim for 20 ms per 1080p frame, 70 ms for long smears. Keep it with the edit in `output/work/<edit-name>/`. Save it to the library only after the user has seen it and agreed.
- **Other VFX.** Look in `edit_visuals.catalog`. For custom pixel work, try `clipflow.sdk.check_pixel_code({"code": code, "width": width, "height": height})` at output size. Compare warm `ms_per_frame` separately from `compile_ms`. Check the shot with `clipflow.sdk.audition`.
- **Python effects and SFX.** Vectorize pixel and sample loops. Load resources once per worker. Bound caches and include dimensions and sampled parameters in keys. Compare alpha over light and dark footage or compare PCM with the same seed and controls.
- **Motion graphics.** Reuse DOM nodes in HyperFrames and instance repeated Blender geometry. Check motion and frame timing in a draft.
- **Revisions.** With `EditSources.render`, include every affected frame range and transition tail in `changed`. Use `changed=[]` for audio-only revisions. Omit it for global changes. Check `redrawn`.

- [Python rendering](references/python-rendering.md) covers SDK imports, custom effect packages, parallel rendering and revisions.
- [Effect performance](references/effect-performance.md) covers CPU and GPU limits, frame timing and measurement.
