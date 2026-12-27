# Python rendering

Import `EditSources` from `clipflow.sdk`. Pass output frame numbers to `overlay`, even when the source starts elsewhere.

## Custom effect packages

Review the source before execution. Import `VFXParams` and `VFXContext` from `clipflow.core.contracts.effects.custom_vfx`. Subclass `VFXParams` for settings. In `render(frame, context, params)`, preserve premultiplied float32 RGBA.

For direct rendering, import `EffectStack` from `clipflow.core.contracts.effects.effect_stack` and `render_stack` from `clipflow.picture.rendering.raster.stack_cpu`. Build the stack once and call `render_stack(rgba, stack, frame, frame_count=count)` with a zero-based local frame.

## Parallel rendering

Define a top-level `draw(n)` returning a uint8 BGR frame. Guard `sources.render(...)` with `if __name__ == "__main__":`. Group dependent frames with `together`. For revisions, set `base` to the previous render and write to a new path.
