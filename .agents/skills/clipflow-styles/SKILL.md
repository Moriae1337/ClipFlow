---
name: clipflow-styles
description: Create, revise or apply a reusable editing style. Use when the user shares reference edits, asks to match or save a look, describes a style of their own, or names a saved style.
---

# Reusable editing styles

A style is `style.md` + reference video (and optional `.mp4` preview) in the shared library, pointing to effects/sounds by reference. `tool.action` means `tool(action="action", options={...})`.

## Apply

- List with `compose_layers.styles`, open with `compose_layers.style`. Read `style.md` and watch the reference before picking shots.
- Never copy reference assets into the edit (footage, music, SFX, logo, literal words). If `style.md` disagrees with the reference, follow the reference and tell the user (unless `style.md` marks an intentional change).
- Brief wins over style; music sets pace. Pick strength inside the range by hit intensity, compare to the reference, and keep the user's subject recognizable.
- Rebuild effects listed as `missing` from their description. Skip any trait that hurts the scene and report it.

## Create from references

Use user-supplied files; ask before downloading. If longer than 2 min, ask which part carries the style.

### Watch all of it

- **Overview:** `review_edit.frames` start to end, dense enough to catch every change.
- **Look close:** thumbnails only show *where* to look. Open every shot and every effect stage at `320+ px/frame`. Record colors and frame share, light/shadow, texture, edges, distortion and each effect's layers.
- **Joins:** study separately after the shots. Open each distinct join **frame by frame, large**, against a calm frame of the same shot. Stacked effects blend together — list every difference separately (motion, distortion, color, light, sharpness, texture), where it starts in frame, what stays visible and how it fades.
- **Motion:** per distinct shot, compare first, middle and last frames large. Separate camera (drift, push, roll, shake), subject and speed curve. If the subject shrinks, check edges and background: plain zoom scales evenly; widening lens stretches edges and reveals more scene.
- **Sound:** if the reference has audio, run `review_edit.listen` across the full length (over 15 s: batch `ranges` up to 15 s each); otherwise note it is silent.
- **Check:** for every shot and distinct join, list the large frames actually inspected — count only images you saw. Open any missing ones before writing.

### Separate content from style

Identify the reference's specific characters, places, objects, logos and literal words. Ask: would this stay if the same editor cut a different subject? Drop what is content-specific; keep **how** typography, font look, graphic symbols, framing and effects behave, phrased by role and range.

Put accents where the user's footage calls for them, not on the feature marked in the reference. The user's own subject must stay recognizable in every shot. Everything else follows the reference, including its colors, light and contrast, and how much of the frame each takes.

### Ask before building

Show the traits and questions with your suggested answers, then wait. Skip what the footage already shows and never ask about output frame size/shape (the edit sets it). Ask what they love most and where the reference mismatches their footage (stills vs moving video, different subject, music-only vs added SFX). Skip waiting only if told not to ask, marking choices as guesses.

If the answer names a trait missing from your notes, find it in the reference and measure it before writing about it: in which shots, how many frames, how far.

### Match the traits to ClipFlow

- Effects, joins, assets and overlays: `compose_layers.catalog` (saved: `recipes`; compare: `audition`).
- Color: `compose_layers.grade`.
- Sounds: `design_sound.search` (compare: `compare`).
- Titles, animated graphics and 3D: `compose_layers.overlays`, else [motion design](../clipflow-motion-design/SKILL.md) (built-in text, HyperFrames or Blender).
- Write custom code (`pixel_code` / Python VFX) only for what is missing. Never drop a trait just because no preset fits.

### Check the text against the reference

Draft `style.md` in [this form](#save-a-style), then re-check 2–3 moments per trait in the reference (or the only one, marking it as a single-example guess): order, frequency, strength. Fix mismatches; drop unverified traits unless the user asked for them (note that in `style.md`). Test new effect code on a few frames before saving.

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

## Motion
<camera and speed as ranges; no subject-specific motion>
## Color
<look + grade ranges>
## Sound
<role + loudness vs music; example `shared:sfx/<path>` only if it suits other subjects>
## Keep
<must survive any subject>
## Avoid
<what would break the style>
## Advice
<what to try first, test pitfalls, what to change for other footage>
```

- **Words first.** Rebuildable from `Looks`, `When` and `Strength` alone.
- **Ranges, not single numbers** (include fps/units; mark guesses from a single reference).
- **Only what fits any footage.** Exclude one-edit shots, timings, masks, shot lengths, raw pixel coordinates and output frame shape (the song sets shot lengths). Keep reusable layout patterns (e.g., centered bottom captions).
- **References, not copies (backticks only).** Save effects via `compose_layers.save_recipe` (`custom:<id>`) or `CustomVFXLibrary(".").save` from `clipflow.sdk` (`python:<revision>`: one file with `render(frame, context, params)` for any video). Built-ins use catalog IDs. Sounds/graphics use `shared:`; publish `project:` files with `personal=true` first. Name fonts with source and license.

Call `compose_layers.save_style` with `name`, `style`, optional `reference` and optional `.mp4` `preview`. It auto-publishes referenced project `custom:`/`python:` effects to the shared library and rejects references other projects cannot find. Omit `reference` when sharing someone else's video. Read code in a style someone else made and ask before running it.

## Revise

Change only the traits the user names. Save with `replace=true` (keeps previous version and `reference`). Re-render `preview` or it is dropped as outdated.
