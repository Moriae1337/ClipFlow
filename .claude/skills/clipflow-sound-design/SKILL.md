---
name: clipflow-sound-design
description: Sound for video in ClipFlow - dialogue, voice-over, music, sound effects, processing, mixing and sound checks. Use for every full edit and whenever any sound is added, changed or fixed.
---

# Sound design

## Listen first

You do not know this song, voice or scene until you listen to it. Never guess from the title, the picture or memory, and never skip sound: it matters as much as the picture. Audio does not reach you directly, so listen through the tools:

- **The song:** `inspect_music` gives its structure, beats, changes and quiet parts. Go through the whole song before you cut to it, then look closely at the part you use.
- **The words:** `inspect_scene.lines` gives what is said and when.
- **Loudness and silence:** `review_edit.measure` gives levels, peaks and quiet intervals.

Listen again after every mix. Run `review_edit.measure` on the finished file, pass the previous version as `reference` and put `marks` on lines, hits and transitions. Fix whatever disappeared, became too quiet or plays at the wrong moment.

Numbers do not tell whether it sounds good. At the end tell the user that the sound was measured, not heard, and which moments to listen to.

## Voice

Use a line when it tells the story, reveals a character or suits the footage. Find it with `inspect_scene.lines`. If something covers the words, compare cleaned versions with `prepare_audio.compare`.

## Voice-over

Add it when the edit needs a narrator or words the video does not have. Create a natural voice with `search_online.narrate`: Fish Audio, ElevenLabs or Gemini, with the user's permission. Add a finished recording with `prepare_audio.narrate`. Try one phrase first, then make the rest.

## Music

Music sets mood and movement. Find its changes and strong moments with `inspect_music`. Shape its volume with `envelope` when that strengthens the scene or gives room to another sound.

## Sounds

Add SFX to key moments. Compare the literal sound with similar motion in another material. Try welding sparks for scattering particles, reversed cracking ice for their return.

Extract (`prepare_audio.separate`), find (`design_sound.search`) or create sounds (`design_sound.synthesize`). Check timing and overlap against the original in `design_sound.compare`. Layer only missing attack, body or tail. Match rate to motion. Use `anchor: "peak"` for contact peaks.

Read [clipflow-performance](../clipflow-performance/SKILL.md) before writing a Python SFX generator.

## Processing

Change a sound to convey space, distance, memory, tension or a break. Choose the processing with `mix_audio.effects`. It applies to a whole track, so give a single sound its own track.

## Together

Check overlapping effects together against the voice or music meant to lead. Compare RMS and peaks over the same short passage with and without the effects. Keep voice and music levels fixed. Muting a track cancels its `duck_db` effect on music, so preserve ducking by turning its gain all the way down in the comparison copy.

In `design_sound.compare`, mark speech ranges and treat `speech_overlap` as a warning. If the effects risk burying a word or the beat, lower, shorten or remove a competing layer and recheck. Keep a deliberate impact that briefly takes the lead.

## Mix

If the cut is ready, start from `mix_audio.from_cut`. Build with `mix_audio.render`, then check the result as described at the top. For a fix, change only the track that needs it.

## Pitfalls

- Put library sounds only on `sfx` tracks, even wind. `design_sound.source` does not open them.
- If `peak_dbtp` is above -1, lower `ceiling_db`.
