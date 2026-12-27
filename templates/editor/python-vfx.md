# Python effects

Import `EditSources` and `visual_catalog` from `clipflow.sdk`. Search for an existing look with `compose_layers(action="catalog", options={"intent": "..."})`. Compare candidates on the same source frames with `EditSources.audition` and inspect the returned sheets. Check revised text and colors visually. A `placement_only` result leaves the words unchanged.

Use `EditSources.overlay` with the selected SDK settings and an output start frame. Keep source frame numbers separate from the output clock.

For direct rendering, import `EffectStack` from `clipflow.core.contracts.effects.effect_stack` and `render_stack` from `clipflow.picture.rendering.raster.stack_cpu`. Build the stack once. Pass premultiplied float32 RGBA and a zero-based local frame to `render_stack(rgba, stack, frame, frame_count=count)`.
