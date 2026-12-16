# Keep intelligible words and a continuous room

## Identify the intended track

Use `inspect_scene(video=video, action="streams")` before preparation for multiple languages or commentary. Check the actual ordinal. Follow the selected single-stream video in subsequent calls. Keep the original for other needed streams. Use `inspect_scene(video=video, action="lines", options={"start":a,"end":b,"include_details":True})` for neighboring lines and word boundaries. Check uncertainty and overlaps. Whisper timing does not identify a visible speaker.

For a planned chapter, attach the reviewed line to its moment. Inspect `timing.include_words` and word warnings. A reviewed word_sync can anchor an interior word. `prepare_audio.revise` replaces **all** placed voices in a new trial with fixed picture timing. Keep wanted lines and repeat check_cut. Verify the first consonant and the last syllable.

## Choose a voice

Listen to the same source interval first. Mute competing additions to see whether the voice needs repair. For hard cases compare the following on a short window including a pause.

```python
takes = prepare_audio(options={"path":video, "start":a, "end":b,
    "model":"both", "environment":True, "bed":background, "bed_start":cue})
```

Omit both bed fields if there is no clean comparison bed. Never use a bed containing that same voice. Original retains baked-in sound. BandIt and Demucs each supply one voice, with shared BandIt effects when requested. Compare intelligibility, lost breaths, watery consonants, music leakage and room changes at similar levels. Prefer an equally clear original. A short comparison is evidence for that passage only. For longer spans use `prepare_audio.separate` and inspect windows. Excerpt file zero already corresponds to the source start.

## Apply the decision

The comparison does not change the cut. To add a selected take to a versioned mix use `mix_audio.place` with the destination path, expected_version, chosen audio_lock as take and preview-relative at. This appends the selected tracks without its listening bed. Remove conflicting source material from a working copy first. Cross-check scene effects for repeated ambience. Re-render the new path and listen across both joins.

For visible speech, compare moving picture with the final audio. If they disagree, fix the source, timing or shot. Do not mark an unreviewed line clean or describe a waveform as proof of lip sync.
