---
name: clipflow-sound-design
description: Sound for video in ClipFlow - dialogue, voice-over, music, sound effects, processing, mixing and sound checks. Use for every full edit and whenever any sound is added, changed or fixed.
---

# Sound design

## Listen first

You do not know this song, voice or scene until you listen to it. Never guess from the title, the picture or memory, and never skip sound: it matters as much as the picture. Audio does not reach you directly, so listen through the tools:

- **The song:** Go through the whole song before you cut to it, then look closely at the part you use.
- **The words:** `prepare_audio.lines` gives what is said and when.
- **Loudness and silence:** Measure levels, peaks and quiet intervals locally.

Listen again after every mix. Measure the finished file and compare lines, hits and transitions with the previous version. Fix whatever disappeared, became too quiet or plays at the wrong moment.

Numbers do not tell whether it sounds good. At the end tell the user that the sound was measured, not heard, and which moments to listen to.

## Voice

Use a line when it tells the story, reveals a character or suits the footage. Find it with `prepare_audio.lines`. If something covers the words, compare short excerpts with `clipflow.sound.sound_timeline.compare_source(ws, request)` using a `SourceComparison` request.

## Voice-over

Add it when the edit needs a narrator or words the video does not have. Create a natural voice with `search_online.narrate`: Fish Audio, ElevenLabs or Gemini, with the user's permission. Add a finished recording with `prepare_audio.narrate`. Try one phrase first, then make the rest.

## Music

Music sets mood and movement. Shape its volume with `envelope` when that strengthens the scene or gives room to another sound.

## Sounds

Add SFX to key moments. Compare the literal sound with similar motion in another material. Try welding sparks for scattering particles, reversed cracking ice for their return.

Extract (`prepare_audio.separate`), find (`prepare_audio.search`) or create sounds with a Python generator. Compare the mix with the original locally. Layer only missing attack, body or tail. Match rate to motion. Align the sound peak with contact.

Read [clipflow-performance](../clipflow-performance/SKILL.md) before writing a Python SFX generator.

## Processing

Check `audio-effects/*.py` under `clipflow.core.paths.library_root()` and the project's `.clipflow-library` before writing a processor. Review the source before running it. Save reusable effects as descriptive Python files with a function like `process(samples, sample_rate, **params)` for floating-point audio shaped (frames, channels). Use the shared Library for reuse across projects. Render to WAV before placing in a mix.

## Together

Check overlapping effects together against the voice or music meant to lead. Compare RMS and peaks over the same short passage with and without the effects. Keep voice and music levels fixed. Muting a track cancels its `duck_db` effect on music, so preserve ducking by turning its gain all the way down in the comparison copy.

If the effects risk burying a word or the beat, lower, shorten or remove a competing layer and recheck. Keep a deliberate impact that briefly takes the lead.

## Mix

Mix with a script. For an existing `AudioTimeline`, use `clipflow.sound.sound_timeline.mix_audio(workspace, plan)` and read the returned `["master"]` path. For a fix, change only the track that needs it.

## Pitfalls

- Put library sounds only on `sfx` tracks, even wind. For custom generators, use `clipflow.sdk.render_sfx_draft` to test, `clipflow.sdk.save_sfx_generator` to save and `clipflow.sdk.checkout_sfx_source` to retrieve the code.
- If `peak_dbtp` is above -1, lower `ceiling_db`.
