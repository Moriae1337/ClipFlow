---
name: clipflow-sound-design
description: Sound for video in ClipFlow - dialogue, voice-over, music, sound effects, processing, mixing and sound checks. Use for every full edit and whenever any sound is added, changed or fixed.
---

# Sound design

## Listen and measure

Listen when supported and check levels locally.

- **Before you start**, find out what already plays: words with `prepare_audio.lines`, loudness and silence with FFmpeg.
- **After every mix**, measure the finished file locally. Compare lines, hits and transitions with the previous version. Fix whatever disappeared, became too quiet or plays at the wrong moment.
- **At the end**, tell the user which moments you listened to and what you only measured.

## Voice

Use a line when it tells the story, reveals a character or suits the footage. Find it with `prepare_audio.lines`. If something covers the words, compare short excerpts with `clipflow.sound.sound_timeline.compare_source(ws, request)` using a `SourceComparison` request.

## Voice-over

Add it when the edit needs a narrator or words the video does not have. Create a natural voice with `search_online.narrate`: Fish Audio, ElevenLabs or Gemini, with the user's permission. Add a finished recording with `prepare_audio.narrate`. Try one phrase first, then make the rest.

## Music

Music sets mood and movement. Shape its volume with `envelope` when that strengthens the scene or gives room to another sound.

## Sounds

Add SFX to key moments. Compare the literal sound with similar motion in another material. Try welding sparks for scattering particles, reversed cracking ice for their return.

Extract (`prepare_audio.separate`), find (`prepare_audio.search`) or create sounds with a Python generator or the Sound plugin. Compare the mix with the original locally. Layer only missing attack, body or tail. Match rate to motion. Align the sound peak with contact.

Read [clipflow-performance](../clipflow-performance/SKILL.md) before writing a Python SFX generator.

## Processing

Check `audio-effects/*.py` under `clipflow.core.paths.library_root()` and the project's `.clipflow-library` before writing a processor. Review the source before running it. Save reusable effects as descriptive Python files with a function like `process(samples, sample_rate, **params)` for floating-point audio shaped (frames, channels). Use the shared Library for reuse across projects. Render to WAV before placing in a mix.

## Together

Everything may play at once. If something important gets lost, change the level, the timing or the sound itself. `duck_db` lowers the music under another sound.

## Mix

Mix with a script. For an existing `AudioTimeline`, use `clipflow.sound.sound_timeline.mix_audio(workspace, plan)` and read the returned `["master"]` path. For a fix, change only the track that needs it.

## Pitfalls

- Put library sounds only on `sfx` tracks, even wind. For custom generators, use `clipflow.sdk.render_sfx_draft` to test, `clipflow.sdk.save_sfx_generator` to save and `clipflow.sdk.checkout_sfx_source` to retrieve the code.
- If `peak_dbtp` is above -1, lower `ceiling_db`.
