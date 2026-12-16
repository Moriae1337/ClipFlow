# Sound Mixing

## Level decisions

Evaluate effects against simultaneous sounds.
Dialogue elsewhere in the scene does not require
quieter effects during pauses.

If an accent feels weak, determine whether the cause
is gain, masking, timing or sound selection.
Adjust the relevant parameter and compare.
Check for masking and excessive peaks.

If dialogue becomes unclear, mute the competing
effect first to isolate the cause.

## Spatial placement

Consider panning when direction, movement or
off-screen position contributes to the scene.

Compare against centered placement.
Avoid unnecessary movement across the stereo field.

## ClipFlow behavior

design_sound.overlay duck_db attenuates the entire original mix,
including dialogue.

mix_audio event duck_db attenuates music tracks only.

Preserve required tracks and existing gain automation.
Static gain and envelope values add in dB. Event curves follow local playback
time. Track curves follow preview time. For a single background such as rain,
use its own envelope or a compressor keyed by the voice via sidechain_track.
Check pauses and overlapping lines for double attenuation. Changing a control
track can change the sound of other tracks even when their settings match.
Use the [workflow](audio-workflow.md) for versioned gain and effect changes.

## Comparison

Change one variable at a time.
Keep unrelated levels and timing fixed.
Retain changes that improve the intended result.
