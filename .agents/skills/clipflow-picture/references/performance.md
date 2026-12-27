# Custom render performance

- Reuse effects from `compose_layers.catalog`. Check accelerated paths with `project_context(guide_for="docs", action="fast-effects")`.
- For a custom look, try `compose_layers.pixel_code` at output size. Compare warm `ms_per_frame` on the same engine separately from `compile_ms`. Verify on the shot with `compose_layers.audition`.
- For Python effects read `project_context(guide_for="docs", action="python-vfx")`. Use `action="custom-vfx"` for reusable packages and `action="edit-sources"` for parallel rendering and incremental revisions with `EditSources.render`.
- Vectorize pixel and sample loops. Load resources once per worker and bound caches. Reuse DOM nodes in HyperFrames and instance repeated Blender geometry.

Time the same busy passage before and after a change. Keep settings and seeds fixed. Verify the gain repeats without changing picture, sound, timing or editability.
