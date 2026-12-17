---
name: clipflow-sound-design
description: Edit and review ClipFlow audio for video, including dubbed dialogue, ambience, SFX, picture timing to a supplied track, mix revisions and export checks.
---

# Sound design in ClipFlow

Listen across the cut first. Identify what should stay audible and where silence is intentional. Keep the approved soundtrack for picture-only changes. Prefer ClipFlow over reconstructing a mixer in shell scripts.

Below, `tool.action` means `tool(action="action", options={...})`. Request unfamiliar options with `project_context(guide_for="mix_audio", action="gain")`.

## Choose whose ears we follow

For full edits, start with [BandIt environment and layering](references/environment-and-layering.md) for dialogue, original effects and library comparisons.

For a cut between places, decide when the listener crosses the threshold. Lead with the new room to pull us toward an unseen space, or let the previous room linger under a reaction to keep us with the person left behind. Compare with a direct cut. Keep a hard change if the shock matters. Check that the new bed does not announce an outcome before the picture.

For a vulnerable line, listen through the breath after the last word. Compare a clean isolated take against one with matching air. If the clean voice floats outside the scene, restore the bed separately. Protect a meaningful pause from extra accents.

## Choose the intervention

- **Visible speech or a voice to retain.** Check the [stream, line and word edges](references/dialogue.md). Hear the source before replacing it. For competing background or uncertain separation, compare `prepare_audio.compare` with the same passage in context. Keep one voice and one room bed. Use `mix_audio.place` only after checking for duplicates.
- **A scene feels empty.** Check whether a missing source bed explains it. Restore that first. If contact, motion or a reveal still lacks definition, [search by material](references/sound-selection.md). Listen beyond the top result. Compare the unchanged mix with distinct candidates through `design_sound.compare`. [Layer and test](references/sound-trials.md) only when each layer adds something. Reject a masking effect or keep silence.
- **The impact sounds like the wrong material.** Separate approach, contact and release. Preserve convincing movement. For a soft surface, compare a short low body and a close fabric sound against the original. A bright knock can suggest wood, a rush alone suggests a miss. Match distance and reflections to the scene. Align the audible contact, trim competing tails before speech and mute each added layer in turn.
- **An accent feels weak.** Separate timing, material, masking and level. Check [the audible anchor](references/synchronization.md) and [track timing](references/music-editing.md) before raising gain. For a missing simple texture try [noise synthesis](references/procedural-sfx.md).
- **An existing mix needs revision.** Use the [editable handoff](references/audio-workflow.md) and [mixing guide](references/mixing.md). Compare [processing](references/sound-engine.md), [track presets](references/track-presets.md) or [custom DSP](references/custom-dsp.md) as needed. Save transferable choices only after hearing the benefit.

For a selected voice, the excerpt already has its source bounds. Insert it once with `mix_audio(action="place", options={"path":mix.plan,"expected_version":mix.audio_lock.version,"take":chosen.audio_lock,"at":preview_second})`. Render the returned path with `mix_audio(options={"plan":placed.path})`. Listen to that master via `review_edit.listen`. Reopening an earlier picture preview misses this revision.

[Review the export](references/review.md) across speech, pauses and tails. Verify the client delivered audio. A file path, peak, transcript or returned audio block alone cannot establish what was heard.
