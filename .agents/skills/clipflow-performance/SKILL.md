---
name: clipflow-performance
description: Write efficient ClipFlow effects, procedural graphics and Python SFX generators. Use for slow renders, benchmarks and incremental redraws. Skip routine editing and playback speed changes.
---

# Render performance

Use MCP for model work such as segmentation and stem separation. For Python scripts, `import clipflow as cf` and create `edit = cf.Edit(fps=fps)` with the output rate.

Time the same busy passage before and after one change. Keep the engine, output settings and seeds fixed. Keep the original if the gain disappears on repeat or the result changes.

- **Basic effects.** `cf.fx` gives ten fast ones for frame scripts: `transform`, `shake`, `blur`, `motion_blur`, `radial_blur`, `glow`, `rgb_split`, `grade`, `grain`, `displace`. Combine them before writing your own, and limit any of them to an object with `cf.fx.blend(before, after, mask)`.
- **New effects.** Write a function in the same form: BGR uint8 in, a new BGR uint8 picture out, `frame` for movement, sizes as fractions of the short side. Compute soft things on a small picture, cache noise, and prefer OpenCV and NumPy calls to pixel loops. Aim for 20 ms per 1080p frame, 70 ms for long smears. Keep it with the edit in `output/work/<edit-name>/`. Save it to the library only after the user has seen it and agreed.
- **Basic sounds.** `cf.sfx` gives ten: `whoosh`, `impact`, `sub_drop`, `riser`, `reverse`, `click`, `glitch`, `static`, `shimmer`, `rumble`. Print `help(cf.sfx)` for the controls. Combine with `cf.sfx.layer(hit, (tail, 0.2, -6))`, where a part is a sound, its start in seconds and its gain in dB. Bring in a recording with `cf.sfx.load(path, offset, seconds)` and write the result with `cf.sfx.save("output/work/<edit-name>/hit.wav", sound)`.
- **Audio processors.** Use `cf.afx` to process existing audio. Choose `highpass` for rumble, `lowpass` for muffling, `compressor` for peaks, `delay` for distinct echoes or `reverb` for room reflections. Pass float samples shaped (frames, channels) and the sample rate in Hz. Pad with silence for tails. Compare with the dry signal at matched loudness and check headroom.
- **New sounds.** Write a function in the same form: controls in seconds, Hz and shares, a `seed`, float32 stereo of shape (frames, 2) at 48 kHz out. Shape arrays at once instead of looping over samples. Aim for 100 ms per sound. To reuse one, follow [Processing](../clipflow-sound-design/SKILL.md#processing).
- **Python effects and SFX.** Vectorize pixel and sample loops. Load resources once per worker. Bound caches and include dimensions and sampled parameters in keys. Compare alpha over light and dark footage or compare PCM with the same seed and controls.
- **Motion graphics.** Reuse DOM nodes in HyperFrames and instance repeated Blender geometry. Check motion and frame timing in a draft.
- **Revisions.** With `edit.render`, include every affected frame range and transition tail in `changed`. Use `changed=[]` for audio-only revisions. Omit it for global changes. Check `redrawn`.

- [Python rendering](references/python-rendering.md) covers saved effect packages, parallel rendering and revisions.
