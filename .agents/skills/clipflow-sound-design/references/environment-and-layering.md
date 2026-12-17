# Recover a scene before adding library effects

For a selected line, compare on the source clock. Use actual paths and seconds.

```python
takes = prepare_audio(action="compare", options={
    "path": video, "start": a, "end": b, "model": "both", "environment": True})
scene = prepare_audio(action="separate", options={
    "path": video, "start": c, "end": d, "model": "bandit"})
```

Use up to five seconds for comparison. Listen to the same words, breath and pause in all takes. Original carries its baked audio. BandIt and Demucs takes both include the BandIt effects bed when environment is true. Place the winning take once. Do not add a second copy of the bed. If you need independent gain control, use a voice-only separated stem plus one effects stem. Keep the original when separation damages the words more than it helps.

For an action, listen to the relevant part of scene.stems.effects. Reuse an existing stem if it covers the same range. Check for music bleed, voices and watery tails. A source contact at time t falls at t minus stem_origin in the file. For a trim beginning at offset u, place the event at the target contact time minus (t minus stem_origin minus u). Respect timeline bounds. Check sync again after any retiming.

Search the local library for the material missing from the scene. Try an English query such as “soft fabric thud” and a different acoustic cause. A partial index cannot establish a miss. Keep the convincing approach and compare the original, two candidates and a layered version in [sound trials](sound-trials.md). Listen into the next syllable. Remove any layer that adds only loudness or changes the apparent room.

Use the [mix handoff](audio-workflow.md) and review_edit.listen on the final encoded file, in windows up to five seconds. Compare against the approved mix. Check voice clarity, duplicate contacts, environment at both joins and the tail. Return to simultaneous playback before claiming lip sync.
