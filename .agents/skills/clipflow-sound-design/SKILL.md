---
name: clipflow-sound-design
description: Edit and review sound for video in ClipFlow. Use for preserving source audio, dialogue placement, cutting to existing music, Foley, ambience, SFX design, processing, reusable presets, mix revisions and export checks.
---

# Sound design

Start with the brief. Identify the intended change and what must survive.
If the original already serves the scene, keep it. Preserve intentional silence.

For an editable cue, [compare sounds](references/sound-trials.md) and
[try the engine](references/sound-engine.md). Listen beyond the first
search result. Check existing presets and recipes. Save reusable winners,
verify them on another sound or cue and report their IDs.

When effects are allowed, listen across the cut. What already carries the
motion, contact and aftermath? Match material and weight. Check the audible
attack against the frame, musical accent and reaction. A second hit can
suggest a second action.

Compare plausible recordings or treatments with the unchanged passage at
similar loudness in `audition_sfx`, with music and voices in place. Listen
for distance, width and background on both sides. If the scene sound dropped
out, compare restoring it in `mix_audio` before adding Foley. [Test the fit](references/sound-selection.md#selection)
by muting a layer and listening through the next word or beat.

Keep scene beds, music and speech out of `save_sfx_recipe`. Save only reusable
effects together, or just the processing with `save_audio_preset`.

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
