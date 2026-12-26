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

Add a sound to give an action weight, connect shots across a transition or make a moment memorable. Take it from the scene with `prepare_audio.separate`, find it in the library with `design_sound.search`, or create a simple noise or whoosh with `design_sound.synthesize`. Compare options with `design_sound.compare`. Set `anchor: "peak"` to land the sound exactly on a frame.

## Processing

Change a sound to convey space, distance, memory, tension or a break. Choose the processing with `mix_audio.effects`. It applies to a whole track, so give a single sound its own track.

## Together

Everything may play at once. If something important gets lost, change the level, the timing or the sound itself. `duck_db` lowers the music under another sound.

## Mix

If the cut is ready, start from `mix_audio.from_cut`. Build with `mix_audio.render`, then check the result as described at the top. For a fix, change only the track that needs it.

## Pitfalls

- Put library sounds only on `sfx` tracks, even wind. `design_sound.source` does not open them.
- If `peak_dbtp` is above -1, lower `ceiling_db`.
