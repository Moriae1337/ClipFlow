# From a listening test to a reusable sound

## Build short takes

Use an approved mix for the base of `design_sound.compare`. Keep the approach and
tail inside the window. In a window from 5 to 9 seconds with contact at
6.78, the local contact is 1.78. An event at −0.18 relative to contact
lands at 1.60 in that preview. An ordinary `mix_audio` event uses the
plan clock. Source offsets always refer to the recording.

Search with `design_sound.search` and listen to candidate windows. Use recordings from
`shared:sfx`, workspace `pool` or `sfxs`. An arbitrary WAV at the workspace
root can work as the base but fail as an audition layer. For a new texture,
try `design_sound.synthesize` with a short noise recipe. Hold the seed and duration
fixed when comparing brightness. Use the returned WAV path, keep its
recipe and check where the audible attack falls. An energy anchor on a
swell can precede the frame even if the file extends beyond it.

Use the same dry event in two takes. On the second, try this example
`effects` array on the SFX track for a close reflection. These settings
are a listening experiment for a short sound, not a room model.

```json
[
  {"kind":"lowpass","id":"shade","cutoff_hz":3600},
  {"kind":"delay","id":"wall","delay_ms":37,"repeats":1,"mix":0.16}
]
```

Bypass each stage to separate distance from reflection. A fully wet delay
can remove the direct attack. Check `mix_audio(action="effects", options={"kind":"delay"})`
before changing the blend. Inspect `matched`, flags, peaks and tails.
Listen to each take's `preview`. Keep the unadjusted plan for editing.

## Shape an existing track

Use a copy of the full `mix_audio` plan. Keep the dry version and every
other track. Apply music processing only to the separate supplied music
track when permitted. Filtering the base of an audition would also filter
any speech and ambience baked into it. Skip this test on locked music.

Example for a four-second music track. Reduce brightness in the approach,
then reopen by 1.76 s before a 1.78 s accent. Put this object in the
music track's `effects` array.

```json
{
  "id":"focus","kind":"lowpass",
  "cutoff_hz":{"keys":[
    {"at":0,"value":19500},{"at":0.20,"value":19500},
    {"at":0.36,"value":1000},{"at":0.44,"value":19500},
    {"at":1,"value":19500}
  ]}
}
```

Check `mix_audio(action="effects", options={"kind":"lowpass"})`. This parameter uses fractions
of the full track. In a 30 s mix starting at zero the same reopening at
6.76 s needs 6.76 / 30, not 0.44. Recalculate every key. A high cutoff
still processes the signal. To preserve an exact source outside a region,
verify the samples or keep the dry track. Listen for a dull attack, an
abrupt jump or no useful difference. Compare with the original at similar
loudness. Use `mix_audio.effect` on the inspected version, then render
its returned plan. A saved edit alone makes no audio.

## Keep only what travels

| What worked | What to save | Transfer check |
| --- | --- | --- |
| A reusable chain on one track | [Track preset](track-presets.md) via `mix_audio.save` | Inspect before appending to another sound. Render and listen for doubled effects. |
| Placement of several SFX around one cue | `design_sound.save` with selected SFX track names and `at=local_at` from the audition | Inspect source issues, apply at the destination cue, render and check offsets. |
| A generated texture | WAV and `recipe_path` from `design_sound.synthesize` | Replay with the same seed and compare WAV hashes. |
| A relationship driven by the input waveform | [Custom DSP](custom-dsp.md) graph | Measure first, render and check a second input. |

Search `mix_audio.presets` and `design_sound.recipes` first. Inspect likely
matches. Save a new reusable winner when listening supports the choice.
Use the source plan's path and version, then inspect the saved ID. Apply
with the destination plan's own version and the saved entry's version.
Reopen the new plan and compare the render. Keep one-off music curves in
the edit. Exclude the base, speech and music from SFX recipes. Referenced
files must remain available. A workspace library does not follow a new
project directory automatically.
