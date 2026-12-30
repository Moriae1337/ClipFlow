---
name: clipflow-styles
description: Create, revise or apply a reusable editing style. Use when the user shares reference edits, asks to match or save a look, describes a style of their own, or names a saved style.
---

# Reusable editing styles

A style is `style.md` + reference video (and optional `.mp4` preview) in the shared library, pointing to effects/sounds by reference. `tool.action` means `tool(action="action", options={...})`.

## Apply

- Find `styles/<name>/style.md` under `clipflow.core.paths.library_root()`. Read it and watch the reference before picking shots.
- Never copy reference assets into the edit (footage, music, SFX, logo, literal words). If `style.md` disagrees with the reference, follow the reference and tell the user (unless `style.md` marks an intentional change).
- Brief wins over style; music sets pace. Pick strength inside the range by hit intensity, compare to the reference, and keep the user's subject recognizable.
- Start from each trait's `Call` and adjust its values to the new footage. Do not rewrite it as a script.
- Carry over texture, flicker, one-frame accents and speed changes, not only the joins and colors. Do not add those the style lacks unless the brief asks.
- Rebuild effects listed as `missing` from their description. Skip any trait that hurts the scene and report it.

## Create from references

Use user-supplied files; ask before downloading. If longer than 2 min, ask which part carries the style.

### Watch all of it

- **Overview:** Sample frames from start to end, dense enough to catch every change.
- **Look close:** thumbnails only show *where* to look. Open every shot and every effect stage at `320+ px/frame`. Record colors and frame share, light/shadow, texture, edges, distortion and each effect's layers.
- **Texture and light:** in the calm middle of several shots enlarge a flat area (skin, sky, wall) and look for grain, noise or dots. Then step frame by frame for flicker and one-frame inserts. Grain covers the area and changes every frame, while compression leaves blocks and specks near edges.
- **Measure what the eye misses:** in the calm middle of each kind of shot, take a flat area and compute, on a 0–255 scale, the spread of the difference between neighboring frames after aligning them (grain), the mean brightness of every frame (flicker, one-frame dips), the difference between whole frames (repeated frames, held shots) and [reverse](#find-reverse). Write the numbers with their shots. What you measured as absent goes under `Avoid` or is left out. An effect that looks like a flaw may be the author's choice: include it in the style.
- **Joins:** study separately after the shots. Open each distinct join **frame by frame, large**, against a calm frame of the same shot. Stacked effects blend together — list every difference separately (motion, distortion, color, light, sharpness, texture), where it starts in frame, what stays visible and how it fades.
- **Motion:** per distinct shot, compare first, middle and last frames large. Separate camera (drift, push, roll, shake), subject and speed curve. Note slow motion, reverse (the subject, or only the camera returning) and whether movement is smooth or held for several frames. If the subject shrinks, check edges and background: plain zoom scales evenly; widening lens stretches edges and reveals more scene.
- **Sound:** if the reference has audio, listen to the full track when supported or measure it locally; otherwise note it is silent.
- **Check:** for every shot and distinct join, list the large frames actually inspected — count only images you saw. Open any missing ones before writing.

### Find reverse

A shot may play forward, then roll back, while a camera zoom hides it.

1. Take the moving shots and cancel the camera movement.
2. Track points across the whole frame and follow whatever still moves the most, even if it is small or near the edge.
3. Write its position in every sharp frame. `0, 2, 4, 5, 5, 4, 2, 0` is reverse, `0, 2, 4, 6, 8` is not. If nothing moves on its own, it is only the camera. If you cannot tell, say so.
4. If found, save it as a trait with a ready `Call`: `time_map` keys `start, peak, start`, with the peak where it turned.

### Separate content from style

Identify the reference's specific characters, places, objects, logos and literal words. Ask: would this stay if the same editor cut a different subject? Drop what is content-specific; keep **how** typography, font look, graphic symbols, framing and effects behave, phrased by role and range.

Put accents where the user's footage calls for them, not on the feature marked in the reference. The user's own subject must stay recognizable in every shot. Everything else follows the reference, including its colors, light and contrast, and how much of the frame each takes.

### Ask before building

Show the traits and questions with your suggested answers, then wait. Skip what the footage already shows and never ask about output frame size/shape (the edit sets it). Ask what they love most and where the reference mismatches their footage (stills vs moving video, different subject, music-only vs added SFX). Skip waiting only if told not to ask, marking choices as guesses.

If the answer names a trait missing from your notes, find it in the reference and measure it before writing about it: in which shots, how many frames, how far.

### Match the traits to ClipFlow

- Effects, joins, assets and overlays: `edit_visuals.catalog` (compare with `clipflow.sdk.audition`).
- Color: measure with `clipflow.agent.media_tools.analyze_color(ws, video, timestamps)` and grade in the edit script.
- Sounds: `prepare_audio.search`.
- Titles, animated graphics and 3D: `edit_visuals.catalog` with `types=["overlay"]`, else [motion design](../clipflow-motion-design/SKILL.md) (built-in text, HyperFrames or Blender).
- Speed, freeze, reverse, interpolation, crop and camera: clip fields of `edit_visuals.render`, see [many shots in one call](../clipflow-picture/SKILL.md#many-shots-in-one-call).
- Write custom code (`pixel_code` / Python VFX) only for what is missing. Never drop a trait just because no preset fits.

### Check the text against the reference

Draft `style.md` in [this form](#save-a-style), then re-check 2–3 moments per trait in the reference (or the only one, marking it as a single-example guess): order, frequency, strength. Fix mismatches; drop unverified traits unless the user asked for them (note that in `style.md`). Run every `Call` once on a few frames, of the reference if there is no footage, and look at the result before saving. Do not save those frames.

### Render a preview when asked

Cut from the user's footage, long enough to show the main looks, motion and joins. Keep moving footage moving unless stills were chosen. Compare large frames with the reference and fix mismatches. Take added SFX from the library (not from the footage), balanced to the music like the reference.

## Create from words

Draft traits → [ask before building](#ask-before-building) → [match to ClipFlow](#match-the-traits-to-clipflow) → offer a [preview](#render-a-preview-when-asked) if footage exists.

## Save a style

Write `style.md` for an editor who has never seen the reference and works with other footage and another song:

```markdown
# <name>
<one plain sentence: what the viewer feels — required by save_style>
<2–3 lines: what they see and hear>
Made from: <reference files, or "user description">
Approved: <yes / open items / untested on footage>

## Traits (strongest first)
### <name>
Looks: <stages; for a join: every change from last frames of old shot to first calm frame of new one>
When: <fits / does not belong>
Strength: <range + what moves it>
Effect: `custom:<id>`
Call: <the clip fields or action that makes it, as JSON that ran, with the values to change named>

## Motion
<camera and speed as ranges, slow motion, reverse, smooth or stepped; no subject-specific motion>
## Color
<look + grade ranges>
## Sound
<role + loudness vs music; example `shared:sfx/<path>` only if it suits other subjects>
## Keep
<must survive any subject>
## Avoid
<what would break the style; only what you checked the reference lacks>
## Advice
<what to try first, test pitfalls, what to change for other footage>
```

- **Words first.** Rebuildable from `Looks`, `When` and `Strength` alone. `Call` saves the next editor from writing it again.
- **Ranges, not single numbers** (include fps/units; mark guesses from a single reference).
- **Only what fits any footage.** Exclude one-edit shots, timings, masks, shot lengths, raw pixel coordinates and output frame shape (the song sets shot lengths). Keep reusable layout patterns (e.g., centered bottom captions).
- **References, not copies (backticks only).** Save effects via `clipflow.picture.effects.custom_recipes.save_custom` (`custom:<id>`) or `CustomVFXLibrary(".").save` from `clipflow.sdk` (`python:<revision>`: one file with `render(frame, context, params)` for any video). Built-ins use catalog IDs. Sounds/graphics use `shared:`; publish `project:` files with `personal=true` first. Name fonts with source and license.

Call `clipflow.sdk.save_style(".", name=name, style=style)` with optional `reference` and optional `.mp4` `preview`. It auto-publishes referenced project `custom:`/`python:` effects to the shared library and rejects references other projects cannot find. Omit `reference` when sharing someone else's video. Read code in a style someone else made and ask before running it.

## Revise

Change only the traits the user names. Save with `replace=true` (keeps previous version and `reference`). Re-render `preview` or it is dropped as outdated.
