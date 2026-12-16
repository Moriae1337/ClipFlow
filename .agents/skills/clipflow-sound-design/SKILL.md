---
name: clipflow-sound-design
description: Edit and review sound for video in ClipFlow. Use for preserving source audio, dialogue placement, cutting to existing music, Foley, ambience, SFX design, processing, reusable presets, mix revisions and export checks.
---

# Sound design

Start with the brief. Identify the intended change and what must survive.
If the original already serves the scene, keep it. Preserve intentional silence.

When effects are allowed, listen for movement that gets lost under music.
If a change might help, use `audition_sfx` to hear different recordings
against the same original passage before deciding. If a beat already lands
the contact, try a short approach. Listen through the next word or beat,
mute each layer and keep the original if it works better. Use `save_sfx_recipe`
for a combination worth reusing. Save just the processing with `save_audio_preset`.

Before replacing any audio, account for **each source and stream**, including
room tone between words and after cuts. Check the same pauses on export.
For a title-only change, keep the approved audio and verify it after rendering.

Use the connected ClipFlow tools first. Check the live arguments before use.
If a command is missing, preserve the editable source, use a supported fallback
and disclose the gap. Avoid rebuilding a working operation in a script.

Read only the decisions needed for this edit.

- [Workflow](references/audio-workflow.md) — transfer a cut, preserve backgrounds,
  revise one element and reopen the reviewed mix.
- [Dialogue](references/dialogue.md) — choose a stream, place words and decide
  whether a separated voice helps.
- [Music editing](references/music-editing.md) — align picture with an existing
  track while respecting fixed cuts.
- [Selection](references/sound-selection.md) and [synchronization](references/synchronization.md)
  — decide whether to add a sound, find it and align its audible event.
- [Procedural SFX](references/procedural-sfx.md) — make a short noise effect
  when a recording falls short.
- [Mixing](references/mixing.md), [track presets](references/track-presets.md)
  and [custom DSP](references/custom-dsp.md) — balance tracks, reuse a chain
  or process a short recording.
- [Review](references/review.md) — verify the exported file. Distinguish
  measurements from what you actually heard or saw.
