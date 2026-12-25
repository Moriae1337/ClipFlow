---
name: clipflow-styles
description: Create, revise or apply a reusable editing style. Use when the user shares reference edits, asks to match or save a look, describes a style of their own, or names a saved style.
---

# Turn references or words into a style

A style is one instruction, `style.md`, and the reference video it was made from. A preview on the user's footage is optional. ClipFlow keeps them in the shared library, so any project can use them. The instruction describes each effect in words and points to shared effects and sounds.

Here `tool.action` means `tool(action="action", options={...})`.

## Apply a saved style

`compose_layers.styles` lists saved styles, `compose_layers.style` opens one by name. Read the instruction and watch the reference before choosing shots. It shows how the style should look and move. Nothing from it enters the edit: no footage, music, sound, logo or text. If the instruction and the reference disagree, follow the reference and tell the user, unless the instruction says the user wanted it different.

The brief wins over the style, and the music sets the pace. Pick each strength within its range by how hard the moment hits, then compare the result with the reference. Keep the subject recognizable. Rebuild an effect listed as missing from its description. Skip a trait that hurts a scene and say which ones were left out.

## Create from references

Use files the user supplies and ask before downloading anything. If a reference runs longer than two minutes, ask which part carries the style.

### Watch all of it

- **Overview.** `review_edit.frames`, 96 small frames per call, from the first second to the last. Take every frame of a reference up to 15 seconds. For a longer one take 12 per second.
- **Look close.** Small frames only show where to look. List every shot, then open each one and every stage of each effect at 320 pixels or more per frame, before writing any effect. List the small things: colors and how much of the frame each takes, light and shadow, texture, edges, distortion, what each effect is made of.
- **Joins.** Open each different join frame by frame, large. Write where it starts in the frame, what stays visible and how it fades.
- **Motion.** For each different shot, compare its first, middle and last frame large. Write separately what the camera does (drift, push, roll, shake), what the subject does and how the speed changes. If the subject shrinks, check the edges and the background: a plain zoom scales everything equally, a widening lens stretches the edges and shows more of the scene.
- **Sound.** `review_edit.listen` on the full length, up to three 15-second ranges per call.
- **Check.** Write the length, the ranges you heard and, for every shot and every different join, the frames you opened large. Count only images you actually saw. A shot without a large frame, or a join not opened frame by frame, is not watched yet: open it before describing the style.

### Separate the style from its subject

Name the characters, places, objects, symbols and text in the reference. For each trait ask: would it stay if the same editor cut a different subject?

- **Yes:** it is style. "The camera drifts slowly between cuts."
- **No:** leave it out. A rainy city, a hero's hair color, the author's name.
- **Mixed:** rewrite it by role. "A neon sign glows pink" becomes "the brightest light in the shot gets a colored glow".

Put accents where the user's footage calls for them, not on the feature marked in the reference. List what makes the user's own subject recognizable: it must still read in every shot. Everything else follows the reference, including its colors, light and contrast, and how much of the frame each takes.

### Ask before building

Show the user the traits and ask your questions, then stop and wait for the answer. Give your own suggested answer with each question, and do not ask what the footage already shows. Ask what they love most, and about every place where the reference does not fit their footage: still drawings against moving video, a subject that looks different, music alone against added sounds. Skip this only when the user said not to ask; then mark each choice as a guess.

If the answer names a trait missing from your notes, find it in the reference and measure it before writing about it: in which shots, how many frames, how far.

### Match the traits to ClipFlow

Once the traits are written, look for a ready tool for each:

- effects and joins: `compose_layers.catalog`, saved ones in `compose_layers.recipes`
- color: `compose_layers.grade`
- sounds: `design_sound.search`
- titles, animated graphics and 3D: `compose_layers.overlays`, otherwise [motion design](../clipflow-motion-design/SKILL.md) with built-in text, HyperFrames or Blender

Write your own code only for what is missing. Do not drop a trait because no ready effect fits it.

### Check the text against the reference

Write `style.md` in [this form](#save-a-style), then go through the reference once more with it. For each trait open two or three moments where it appears: does the text describe that move, in that order, that often and that strong? Fix what differs. Remove a trait you cannot find, unless the user asked for it; then say so in the text.

Try new effect code on a few frames, then save the style.

### Render a preview when asked

Cut an example from the user's footage, as long as it takes to show the main looks, movement and joins. Moving footage keeps moving unless the user chose stills. Put its large frames beside the reference, go through your list of small things, fix what differs and compare again.

Take effect sounds from the library and wait if it is still indexing. Sounds cut from the footage carry its music and noise: if the search fails, say so and leave the sound out. Balance added sounds with the music as the reference does. If it has none, keep them clear but behind the music. Compare the mix with and without them.

## Create from words

Draft the traits and [ask before building](#ask-before-building). Then [match them to ClipFlow](#match-the-traits-to-clipflow). With no reference to show the style, offer a [preview](#render-a-preview-when-asked) if the user has footage.

## Save a style

`style.md` is written for an editor who has never seen the reference and works with other footage and another song:

```markdown
# <name>

One sentence: what the viewer should feel.
Two or three plain sentences: what they see and hear.

Made from: <reference files, or "user description">
Approved: <yes, or what is still open. Say if it was never tried on footage>

## Traits
Strongest first, down to the small ones. For each:

### <your name for it>
Looks: what appears on screen, stage by stage.
When: which moment calls for it, and where it does not belong.
Strength: a range, and what moves it up or down.
Effect: `custom:<id>`

## Motion
What the camera does, how speed changes within a shot and what makes it stronger, as ranges.
Movement that belongs to the reference's subject stays out.

## Color
How it looks, then grade settings as ranges.

## Sound
The role of each sound and how loud it is against the music. An example: `shared:sfx/<path>`

## Keep
What must survive in any subject.

## Avoid
What would break the style.

## Advice
What to try first, what went wrong in tests, what to change for other footage.
```

- **Words first.** Someone should be able to rebuild the effect from Looks, When and Strength alone. The reference saves them the work.
- **Ranges, not single numbers.** "The flash clears in 5 to 9 frames at 30 fps, slower on the main hits". Mark a guess, such as a trait seen in a single reference.
- **Only what fits any footage.** Leave out shots, timings, masks and placements of one edit, and shot lengths: the song sets them. Describe a sound by its role, "a sharp hit on contact", and name a file only if it suits other subjects.
- **References, not copies.** Put each in backticks. Keep an effect with `compose_layers.save_recipe`, or your own code with `CustomVFXLibrary(".").save` from `clipflow.sdk`, and use the returned `custom:` ID or `python:<revision>`. Code is one file with `render(frame, context, params)` that takes any video. Built-in effects go by their catalog ID. Sounds and graphics use their `shared:` path; one that landed in the project folder (`project:`) needs publishing with `personal=true`. Name a font with its source and license.

Then call `compose_layers.save_style` with the name, `style.md`, the original video as `reference` and the preview if there is one. It shares the effects you referenced and refuses a reference other projects cannot find.

The reference is someone else's video, kept for viewing only: leave it out when the user shares the style. Read code in a style someone else made and ask before running it.

## Revise

Change only the traits the user names. Save with `replace=true`: the previous version and the reference are kept. If the style has a preview, render it again, otherwise it is dropped as outdated.
