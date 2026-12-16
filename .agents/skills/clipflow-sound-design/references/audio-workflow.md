# Preserve the mix through revisions

Check each source and stream. Match every intended voice, ambience and pause to a destination. Track deliberate omissions. A quiet second stream may carry the room under dialogue. If the original already carries it, adding a second layer can change the apparent space.

## Choose the right starting point

- For one effect on a finished video, `design_sound.overlay` keeps the existing soundtrack. For editable tracks use `mix_audio.render` with a complete plan. A replacement mix can lose sound omitted from the plan. Retain an approved flat track once if it is the only surviving version.
- For a completed preview use `mix_audio(action="from_cut", options={"plan":trial.plan})` or ordered `plans`. Use the original trial paths, never the rendered MP4. Check scene_status and warnings against the approved preview. A short, quiet or retimed clip can be missing. The reconstructed mix is approximate.
- For a saved mix use `mix_audio.inspect` with include_plan. The summary omits events. For a direct assembly keep the requested source and silence. No extra track is needed merely to access planning tools.

## Work on a version

```python
snapshot = mix_audio(action="inspect", options={"path":mix.plan,"include_plan":True})
copy = mix_audio(action="gain", options={"path":snapshot.path,
    "expected_version":snapshot.version,"track":name,"gain_db":new_absolute_db})
updated = mix_audio(options={"plan":copy.path})
```

Use absolute dB, adding a relative change to the current value first. Envelopes remain active. Reinspect on a version conflict. For effect changes use `mix_audio.effect` with the track and effect ID. A saved revision needs a render. Keep the previous plan and master.

## Deliver

Pass the reviewed audio_lock to `export_edit` for preflight and render. Check the track list. When replacing a locked mix, update audio and audio_lock together in a project copy. Picture-only work should preserve both. Reopen the saved project and [review](review.md) source pauses, master, decoded export and unchanged regions against the parent. A matching lock can reproduce a mix that already omitted a layer.
