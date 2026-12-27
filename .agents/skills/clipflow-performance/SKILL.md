---
name: clipflow-performance
description: Write efficient ClipFlow effects, procedural graphics and Python SFX generators. Use for slow renders, benchmarks and incremental redraws. Skip routine editing and playback speed changes.
---

# Render performance

Time the same busy passage before and after one change. Keep the engine, output settings and seeds fixed. Keep the original if the gain disappears on repeat or the result changes.

- **VFX.** Check `compose_layers.catalog` first. For custom pixel work, try `compose_layers.pixel_code` at output size. Compare warm `ms_per_frame` separately from `compile_ms`. Check the shot with `compose_layers.audition`.
- **Python effects and SFX.** Vectorize pixel and sample loops. Load resources once per worker. Bound caches and include dimensions and sampled parameters in keys. Compare alpha over light and dark footage or compare PCM with the same seed and controls.
- **Motion graphics.** Reuse DOM nodes in HyperFrames and instance repeated Blender geometry. Check motion and frame timing in a draft.
- **Revisions.** With `EditSources.render`, include every affected frame range and transition tail in `changed`. Use `changed=[]` for audio-only revisions. Omit it for global changes. Check `redrawn`.

- [Python rendering](references/python-rendering.md) covers SDK imports, custom effect packages, parallel rendering and revisions.
- [Effect performance](references/effect-performance.md) covers CPU and GPU limits, frame timing and measurement.

If the files are unavailable, call `project_context(guide_for="docs", action="python-rendering")` or use `action="effect-performance"`.
