# Custom render performance

Time the same busy passage before and after one change. Keep inputs, output settings and hardware fixed. Keep the original if the gain disappears on repeat or the result changes.

- **Pixel code.** `ms_per_frame` is the fastest warm synthetic frame. Inspect `passes` for repeated sampling or blur. Recheck on the shot with `compose_layers.audition`, especially edges in motion.
- **Python VFX and overlays.** Vectorize pixel loops. Cache static grids and masks by size and settings with a bounded cache per worker. Include filter margins when cropping work to a region. Check alpha over light and dark footage.
- **Python edits.** On revisions pass all affected `[start, end)` ranges to `EditSources.render(changed=...)`, including transition tails. Use `changed=[]` for audio-only fixes. Check `redrawn` and `seconds`.
- **HyperFrames.** If moving elements trigger layout each frame, animate transforms on existing nodes. Check text wrapping and alignment.
- **Blender.** Instance repeated geometry. Compare the same camera frames with `design_graphics.preview` and check motion in a draft.
- **Python SFX.** Vectorize sample loops and precompute fixed coefficients. Compare PCM from the same seed and controls, then listen for changes in attack and decay.
