# Preserve the mix across edits

## Before replacing sound

For each source, list its streams with select_source_audio where available.
Match each needed interval to a destination track and preview time. Mark
intentional omissions and unresolved streams. Check a pause in each shot,
including both sides of a cut. A separate quiet stream can carry the room
under dialogue. Keep it unless the brief or comparison supports its removal.
If a full mix already carries that room, avoid doubling it with another layer.

For one addition to a finished video, mix_sfx retains the existing mix.
For independent revisions, use mix_audio with the complete AudioTimeline.
Both mix_audio with video and a project audio plan replace existing sound.
If only the finished mix survives, keep it as a base and disclose that its
parts cannot be adjusted independently. Avoid also adding the same dialogue.

## Recover and revise

- For a direct assembly without a song, build the AudioTimeline from the
  selected sources. Do not introduce a music bed to use chapter tools.
- Only for an existing apply_cut result, give cut_audio_plan the original
  chapter inputs in order.
  Match the returned preview and edit plan. Check scene_status and warnings.
  Resolve missing scene audio before rebuilding. Compare approximations
  against the approved cut.
- For a saved mix, use inspect_audio_plan with include_plan when supported.
  Otherwise read the original audio.json. An effects summary omits events.
- Change one event or track with revise_audio_gain and the checked version.
  For a relative request, add the delta to the existing gain_db. The tool
  sets an absolute value. Preserve the envelope. Reinspect on conflict.
  For an effect use revise_audio_effect with its track and ID.
- Keep the parent. Pass the returned full plan object to mix_audio.
  Its response points to a new audio.json. Retain it, the media and master.

## Deliver and reopen

Pass the reviewed audio_lock to render_project for preflight and render
when supported. Check the proposed track list. If replacing a locked mix,
update audio and audio_lock together in a project copy. For picture-only
revisions keep both unchanged. Reopen the saved project.json and compare
the master, decoded export and unchanged regions with the parent.
A matching lock can reproduce a mix that was already missing a layer.
[Review](review.md) against source pauses as well as the master.
