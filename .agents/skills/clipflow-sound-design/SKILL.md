---
name: clipflow-sound-design
description: Edit and review ClipFlow audio for video, including dubbed dialogue, ambience, SFX, picture timing to a supplied track, mix revisions and export checks.
---

# Build the mix

On full edits follow the steps below. For a repair, work only on the affected layers. Keep locked audio untouched. Here `tool.action` means `tool(action="action", options={...})`.

1. **Locate speech.** Check [streams and words](references/dialogue.md). Listen across both ends of each selected line. Compare Original, BandIt and Demucs with `prepare_audio.compare` using `model="both"` and `environment=true`.
2. **Recover the room.** Use [BandIt effects](references/environment-and-layering.md) for ambience and action. A separated take with environment already includes that bed. Remove conflicting audio first. `mix_audio.place` appends the take once and leaves existing tracks intact.
3. **Search the library.** Pick one meaningful contact or reveal even if the source sounds good. Call `design_sound.search` with `folders=["shared:sfx"]` and an English [material and action](references/sound-selection.md) query. If partial, check `design_sound.index` status and retry when ready. Report unavailable coverage.
4. **Compare in context.** Listen to the original, two distinct candidates and a [layered take](references/sound-trials.md) via `design_sound.compare`. Align the [audible contact](references/synchronization.md). Keep the source on a tie. Reject masking, wrong distance and doubled impacts.
5. **Verify.** Render the [updated mix](references/audio-workflow.md) with `mix_audio`. Replay the exported passage through the next word with `review_edit.listen`. Check [picture and sound](references/review.md) together before claiming sync.

For specific repairs see [levels](references/mixing.md), [processing](references/sound-engine.md), [presets](references/track-presets.md), [DSP](references/custom-dsp.md), [noise](references/procedural-sfx.md) or [music timing](references/music-editing.md).
