# Audio track presets

## Find a starting point

When a track needs processing, check the connected audio tools.
Use list_audio_presets in the current workspace, including in a new session.
Search by purpose and sound. If "delay" misses "echo", try another
name or browse the list before building a new chain.
Use inspect_audio_preset to compare effect order, settings and automation.
If library tools are missing, keep the editable mix and report the gap.

## Try it on a copy

Inspect the destination with inspect_audio_plan. Applying a preset with
apply_audio_preset appends the chain. If stages overlap, adapt the
existing processing instead of stacking the same effect twice.
A new ID can still double an echo. Reinspect on version conflicts.

Adapt the copy with revise_audio_effect. For example, if a repeat overlaps
the next word, shorten the delay or lower its mix. Check fixed times and
the decay against the new scene. Render the full plan with mix_audio.
Use listen_audio when available or review the exported files in a player.
Compare the same passage with and without the change at matched loudness.
Listen for a clearer contact, competing words and a cut-off tail.
Keep the original if the change adds no benefit.

## Decide what to keep

Save a useful new chain automatically when listening confirms a benefit
you can describe for another scene. A short filtered echo that gives dry
contacts depth is a candidate. A tweak to clear one word belongs in the mix.
Skip automatic saving for unheard trials, clip-specific automation or chains
that depend on another track. Measurements alone cannot establish a benefit.

Before saving, recheck the library for equivalent chains, including renamed
effects and minor variations. Reuse the existing entry when it serves the
same purpose. If unsure, keep the plan only. Before using save_audio_preset,
check that every stage of the track chain belongs. Events and track gain
stay in the plan. Name the preset by use and
sound, such as "Contact - short filtered echo". Verify the returned entry
with inspect_audio_preset and report what was reused or saved.
