---
name: clipflow-sound-design
description: Sound for video in ClipFlow - dialogue, voice-over, music, sound effects, processing, mixing and sound checks. Use for every full edit and whenever any sound is added, changed or fixed.
---

# Sound design

Use MCP `prepare_audio` for search, dialogue and separation. In Python, `import clipflow as cf`.

## Listen first

You do not know this song, voice or scene until you listen to it. Never guess from the title, the picture or memory, and never skip sound: it matters as much as the picture. Audio does not reach you directly, so listen through the tools:

- **The song:** Go through the whole song before you cut to it, then look closely at the part you use.
- **The words:** `prepare_audio.lines` gives what is said and when.
- **Loudness and silence:** Measure levels, peaks and quiet intervals locally.

Listen again after every mix. Measure the finished file and compare lines, hits and transitions with the previous version. Fix whatever disappeared, became too quiet or plays at the wrong moment.

Numbers do not tell whether it sounds good. At the end tell the user that the sound was measured, not heard, and which moments to listen to.

## Voice

Use a line when it tells the story, reveals a character or suits the footage. Find it with `prepare_audio.lines`. If something covers the words, separate a short excerpt with `model="both"` and compare the takes with the original at the same loudness.

## Voice-over

Add it when the edit needs a narrator or words the video does not have. Create a natural voice with `search_online.narrate`: Fish Audio, ElevenLabs or Gemini, with the user's permission. Add a finished recording with `prepare_audio.narrate`. Try one phrase first, then make the rest.

## Music

Music sets mood and movement. Shape its volume when that strengthens the scene or gives room to another sound.

## Sounds

Add SFX to key moments. Compare the literal sound with similar motion in another material. Try welding sparks for scattering particles, reversed cracking ice for their return.

Take a sound from the footage (`prepare_audio.separate`) or the library (`prepare_audio.search`) first. Add a missing layer from the ten in `cf.sfx`, or turn a recording around with `cf.sfx.reverse` and break it up with `cf.sfx.glitch`. Generate a whole sound when no recording fits, with these ten or your own generator. Compare the mix with the original locally. Layer only missing attack, body or tail. Match rate to motion. Align the sound peak with contact.

Read [clipflow-performance](../clipflow-performance/SKILL.md) before writing a Python SFX generator.

## Processing

Use `cf.afx` to process existing audio. Choose `highpass` for rumble, `lowpass` for muffling, `compressor` for peaks, `delay` for distinct echoes or `reverb` for room reflections. Pass float samples shaped (frames, channels) and the sample rate in Hz. Pad with silence for tails. Compare with the dry signal at matched loudness and check headroom.

Look in Live's Audio Effects before writing a processor. Read a saved file before running it. Write `process(samples, sample_rate, **params)` in the same form.

Keep a sound or processor for reuse in `.clipflow-library/sfxs/` or `.clipflow-library/audio-effects/`, with a clear name. Put a sound's script beside its WAV. Copy it to the shared Library only when the user agrees.

## Together

Check overlapping effects together against the voice or music meant to lead. Compare RMS and peaks over the same short passage with and without the effects. Keep voice and music levels fixed.

If the effects risk burying a word or the beat, lower, shorten or remove a competing layer and recheck. Keep a deliberate impact that briefly takes the lead.

## Mix

Mix in the edit's script with FFmpeg or NumPy. Lower the music under speech with `volume` or `sidechaincompress`, add tracks with `amix=normalize=0` and end with `alimiter=limit=0.84:level=0`. Check that the true peak stays below -1 dBTP. Keep every track in its own file, so that a fix changes only one.
