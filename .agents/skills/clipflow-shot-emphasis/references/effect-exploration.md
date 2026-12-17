# Explore effects on the shot

On a stylized edit, inspect the current scene and the adjoining frames. Describe what should move, what should stay readable and when the effect should end. At a change of action, space or emotion, reconsider the treatment. Reuse a prior trial only if it answers the same visual question.

## Find and inspect alternatives

- Search `compose_layers.catalog` with the visual intent in English. Try "follow the moving sleeve while the face stays sharp". Inspect the returned comparisons and routes. Copy the exact candidate ID. A stack operation can be `transform` while a join can be `transition:elastic`. Never construct an ID by prefixing its route. When the first page repeats a familiar trick, pass recent IDs in `used`, browse a different category without intent, or follow the next page. An empty list from `compose_layers.recipes` covers saved custom IDs only.
- Explore the mechanism. For a gesture compare a temporal trace with an anchored transform. Test an inline stack from [Jugg timing](jugg.md#tune-a-transform) when the catalog example pivots around the wrong point. For a release compare changing the background with changing the whole frame. Check `project_context(guide_for="compose_layers", action="audition")` when unsure. Use `design_graphics.catalog` for detailed animation and stack controls when needed. For a recipe, expand its ID with `compose_layers.recipe`, read the component order, curves and handle requirements. Identify which operation supplies the accent.
- Try distinct candidates against bypass over the same actual frames. The following assumes a constant-rate reference and a centered cut at output frame 90. Substitute real IDs and bounds. Keep temporal history inside a shot unless a deliberate overlap is intended.

```json
{"action":"audition","options":{"video":"cut.mp4","start_frame":84,"duration_frames":12,"cut_frame":90,"candidates":["transition:whip_pan","transition:elastic"],"movie":true}}
```

Compare where the eye lands and when movement settles. Inspect the silent movie for cadence where playback is available. Sampled stills can miss a bump. On a held drawing the hand may leave no temporal trace. If an echo brings the previous scene back, move the start inside the shot. Over transitions in a flat reference hold missing handles. Check the intended clips at the real join.

## Two images, one idea

A silhouette, a pause before recognition or a visual rhyme across time can suggest another shot. Look beyond the current cut in the permitted footage. Try a second image only when the association adds meaning. Keep a literal event clear. Compare a cutaway or clean hold if overlap implies an unsupported memory or causal relationship.

Pick an upper shot with useful negative space. Try Screen for light in shadows, Overlay for contrast and Soft Light for a quieter texture. Compare at equal opacity. If a reflection crosses an eye, slip the upper in-point, fade before the crossing or mask the background. If the expression stays weak, restore the eyes from the base with a feathered mask while retaining the surrounding light.

```json
{"action":"audition","options":{"video":"cut.mp4","start_frame":30,"duration_frames":24,"overlay":{"path":"other.mp4","source_start_seconds":1.0,"opacity":0.4},"candidates":["blend:screen","blend:overlay","blend:soft_light"]}}
```

The base starts in frames and the upper clip in seconds. Both need enough footage. The upper clip may be another part of the same video. The base supplies the sound. Use `category="blend"` to explore more modes.

## Build and verify

Use the winning route. For a stack, place returned settings under `effects` in `compose_layers.adjust`. For a blend pass its settings to `compose_layers.add`. Use the latest composition and a fresh layer ID for an additional layer. For a revision use `update`. Put temporal steps in a program and animation effects on their local clock. Fit a [transition](grade-and-join.md#join-two-shots) at the actual outgoing clip index. Check shortened windows and handles.

When combining treatments, start from the stronger one. Compare the first treatment alone with both together. In `compose_layers.audition`, bypass shows the input. To isolate a glitch over Screen, use the Screen composite as the input and audition the glitch on it. For example, deform the background during the approach and let a localized glow resolve on the landing. Stacking identical peaks can hide the action. Recheck the next shot at normal speed with the intended mix. Use the clean version to pinpoint lost detail. Stagger competing peaks or protect the focal area, then compare again. Save a useful self-contained stack or transition via `save_recipe` when reuse is requested and verify the reloaded version.

If only text is available, inspect the settings and report any unseen result. An unavailable action or unreviewed render is a limitation to disclose.

For collage, let an edge from the source reveal a location inside a silhouette. Compare with a simple cutaway. Move the reveal behind the moving hand if the main gesture gets lost.
