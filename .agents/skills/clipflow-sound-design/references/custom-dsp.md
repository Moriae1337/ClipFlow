# Process an existing short recording

Start with audio_effect_catalog or a [track preset](track-presets.md) for
ordinary filtering, dynamics and delay. Use a DSP graph when the input itself
must drive a relationship those controls cannot express. For example, to
suppress quiet detail relative to a changing noise texture, compare multiplying
the input by a short moving average of its absolute amplitude with a simpler
expander. Check that the wanted tail survives at comparable listening levels.

Use a supported short PCM16 WAV. Try apply_audio_dsp with measure_only first.
Inspect level, peak protection and output length. Keep the input and render
a separate WAV for comparison. Check attack position, phase against any dry
layer and the end of delayed sounds. Prefer the simpler version on a tie.

Use save_audio_dsp for a reusable graph. Verify with inspect_audio_dsp and
reapply its recipe_id with apply_audio_dsp on a second input before assuming
it transfers. A graph processes samples offline. Place the resulting WAV
explicitly in the mix. Keep its source and recipe ID for revision.
