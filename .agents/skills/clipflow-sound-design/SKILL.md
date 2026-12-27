---
name: clipflow-sound-design
description: Sound for video in ClipFlow - dialogue, voice-over, music, sound effects, processing, mixing and sound checks. Use for every full edit and whenever any sound is added, changed or fixed.
---

# Sound design

## Listen and measure

Listen with `review_edit.listen`, and measure too: numbers show what is easy to miss by ear.

- **Before you start**, find out what already plays: words with `inspect_scene.lines`, song structure and beats with `inspect_music`, loudness and silence with `review_edit.measure`.
- **After every mix**, measure the finished file with `review_edit.measure`. Pass the previous version as `reference` and put `marks` on lines, hits and transitions. Fix whatever disappeared, became too quiet or plays at the wrong moment.
- **At the end**, tell the user which moments you listened to and what you only measured.

## Voice

Use a line when it tells the story, reveals a character or suits the footage. Find it with `inspect_scene.lines`. If something covers the words, compare cleaned versions with `prepare_audio.compare`.

## Voice-over

Add it when the edit needs a narrator or words the video does not have. Create a natural voice with `search_online.narrate`: Fish Audio, ElevenLabs or Gemini, with the user's permission. Add a finished recording with `prepare_audio.narrate`. Try one phrase first, then make the rest.

## Music

Music sets mood and movement. Find its changes and strong moments with `inspect_music`. Shape its volume with `envelope` when that strengthens the scene or gives room to another sound.

## Sounds

Add SFX to key moments. Compare the literal sound with similar motion in another material. Try welding sparks for scattering particles, reversed cracking ice for their return.

Extract (`prepare_audio.separate`), find (`design_sound.search`) or create sounds (`design_sound.synthesize` or the Sound plugin). Listen against the original in `design_sound.compare`. Layer only missing attack, body or tail. Match rate to motion. Use `anchor: "peak"` for contact peaks.

For slow Python SFX generators, [compare the same event with a fixed seed](../clipflow-picture/references/performance.md).

## Processing

Change a sound to convey space, distance, memory, tension or a break. Choose the processing with `mix_audio.effects`. It applies to a whole track, so give a single sound its own track.

## Together

Everything may play at once. If something important gets lost, change the level, the timing or the sound itself. `duck_db` lowers the music under another sound.

## Mix

If the cut is ready, start from `mix_audio.from_cut`. Build with `mix_audio.render`, then check the result as described at the top. For a fix, change only the track that needs it.

## Pitfalls

- Put library sounds only on `sfx` tracks, even wind. `design_sound.source` does not open them.
- If `peak_dbtp` is above -1, lower `ceiling_db`.
