---
name: clipflow-picture
description: Everything done to a shot in ClipFlow - reading the footage, time remapping, RIFE or FILM motion interpolation, color, masks for any object, camera movement, visual effects, shakes, blur, overlays, blending, transitions and custom looks. Use for every full edit and whenever the picture is changed or fixed.
---

# Picture

Use MCP for masks, interpolation and Library search. In Python, `import clipflow as cf` and use `ws = cf.open_workspace()` for measurements. The [script below](#5-effects) shows how to render the cut.

Work in this order. Drop a result only after seeing it on the real frames.

## 1. Read the shots

Step through each shot and its neighbors frame by frame. Find where the action starts, lands and settles, and where movement and light go.

## 2. Speed and motion

Change the speed inside shots, shape it with curves and make movement smoother.

- **Time remap:** put `clip.time_map` keys on those frames, prepare silent footage with `edit_visuals.prepare_video`. Keep synced speech at normal speed.
- **Curves.** Segments are linear by default. To ease a move, add `outgoing` to the left key or `incoming` to the right key, or both. A handle takes `speed`, the source seconds per output second at that key. Leave holds without handles.
- **Camera movement:** push in, pull out, pan or follow the action with `cf.fx.transform` in the script. Ease every move.
- **Smoother motion:** set `clip.interpolation` to `rife` or `film` with a `clip.time_map`. At normal speed also render at a higher `fps` than the footage. Check for double outlines.
- **Slow motion:** slow the action with `clip.time_map` keys around its peak and turn `interpolation` on if the frames stutter.
- **Reverse:** in fast edits, try a short gesture forward to its peak on a beat, then back. Consider combining it with slow motion and RIFE. Give the next `clip.time_map` key a lower `source`, as in the example below. `source_start` and `source_end` are the lowest and highest `source`. The shot's own sound is left out.

### Many shots in one call

Use `edit_visuals.prepare_video` for a sequence with interpolation. Each clip carries its own speed and crop. Draw effects afterwards in a script. Keep the resulting plan for revisions.

```json
{"width": 720, "height": 1280, "fps": 30, "plan": {"timeline_end": 0.7, "clips": [{
  "asset_path": "source.mp4", "source_start": 12.0, "source_end": 12.3, "timeline_start": 0, "timeline_end": 0.7,
  "time_map": {"keyframes": [{"at": 0, "source": 12.0}, {"at": 0.35, "source": 12.3, "incoming": {"speed": 0}},
                             {"at": 0.4, "source": 12.3}, {"at": 0.7, "source": 12.0}]},
  "interpolation": "rife",
  "framing": {"x": 0.45, "y": 0.5, "zoom": 1.1}}]}}
```

- `framing` crops the original pixels to the output shape. Do not enlarge a letterboxed picture in a script, it turns soft.
- For a still picture, make a short video of it with FFmpeg first and use that as the clip.
- To repeat a passage, repeat its clips at the new times.

## 3. Color

Grade every full edit: match neighboring shots and set the mood. Measure with `cf.analyze_color(ws, video, timestamps)`, preview and apply the grade in the edit script. If you cannot see the difference, go further.

## 4. Segmentation

Make masks to work on parts of the frame separately.

1. `edit_visuals.segment`: put a `box` around any object, get a mask.
2. Check tracking with `edit_visuals.sequence`. If the mask drifts, run `segment` on the affected frames with a new ID and keep the good frames.
3. Read the masks with `cf.mask_frames(ws, mask_id)`. Use `cf.fx.blend(original, processed, mask)` to change the subject or pass `255 - mask` to change the background.

## 5. Effects

Add effects. Match their kind, strength and number to the edit. Draw them in the edit script: `cf.fx` has ten fast ones, and you write the rest in the same form. `print(cf.effect_index())` lists the calls together with effects the user saved.

```python
from functools import lru_cache

import cv2

import clipflow as cf

FPS, SIZE, CUT, TOTAL = 24, (1280, 720), 24, 48
SHOTS = [("first.mp4", 0), ("second.mp4", 0)]  # Path and the source frame shown on film frame 0.


@lru_cache(2)
def movie(path):
    return cv2.VideoCapture(path)


def shot(index, n):
    path, offset = SHOTS[index]
    if movie(path).get(cv2.CAP_PROP_POS_FRAMES) != offset + n:
        movie(path).set(cv2.CAP_PROP_POS_FRAMES, offset + n)
    ok, image = movie(path).read()
    if not ok:
        raise ValueError(f"{path} has no frame {offset + n}")
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)


def draw(n):
    image = cf.fx.grade(shot(int(n >= CUT), n), contrast=1.15, warmth=0.1)
    image = cf.fx.transform(image, scale=1 + 0.08 * (n / TOTAL) ** 2)
    whip = max(0, 1 - abs(n - CUT) / 5)  # Strongest on the cut, gone five frames away.
    if whip:
        image = cf.fx.motion_blur(cf.fx.transform(image, x=0.2 * whip * (1 if n >= CUT else -1)), length=0.3 * whip)
    if n >= CUT:
        image = cf.fx.shake(image, n - CUT, amount=0.03, decay=0.25)
    return cf.fx.grain(image, n)


if __name__ == "__main__":
    edit = cf.Edit(fps=FPS)
    edit.render(draw, frames=TOTAL, output="output/work/night/cut.mp4", cuts=[CUT])
```

- Try two or three versions on the real frames before choosing. Put the peak where the action lands.
- Use shakes and blur in dynamic edits.
- **Grain:** check an enlarged flat area in motion. It should change every frame without hiding faces.
- **Flicker:** vary `exposure` in `cf.fx.grade` for a few frames.
- **One-frame accent:** a solid color, inverted colors (`255 - image`) or a single frame of another shot, placed on a hit.

## 6. Layers and blending

- **Overlay:** find light, dust, texture or other footage with `edit_visuals.catalog`: describe in English what should be seen. Place it with `edit.overlay`, with `peak_frame` on the hit. Pass `change=function` to move, scale or blur the layer first.
- **Blending mode:** set `blend_mode` in `edit.overlay`: `screen` and `add` brighten, `multiply` darkens, `overlay` and `soft_light` add contrast. Add the same video again as a layer to blend it with itself.

## 7. Transitions

Add transitions between shots and mix them with straight cuts.

Draw them in `draw(n)`:

- **On the cut:** change the last frames of the old shot and the first frames of the new one, as the whip above does. Zooms, spins, blurs and flashes work the same way.
- **Both shots at once:** for a few frames read both and mix them with `cf.fx.blend(old, new, share)`. A mask in place of `share` makes a wipe or a reveal: compare a gradient, noise or a moving shape with the progress, and keep its edge soft. It needs spare source frames on both sides of the cut.

Look at the first, middle and last frame of each one.

## 8. Your own looks

Create your own effects, transitions and colors, and mix them with the basic ones. Read [clipflow-performance](../clipflow-performance/SKILL.md) first. Save reusable effects locally with `cf.library.CustomVFXLibrary()`. Share through the [Library offer](../clipflow-editing/references/python.md#reuse-in-the-library).

## 9. Check

Look at the changed frames after each change and at the whole exported file before delivery.

## Pitfalls

- After changing speed or framing, track the mask again.
- For a freeze, repeat the same `source` in two keys. A handle with `speed: 0` eases into or out of the stop.
- `cf.fx.transform` and `cf.fx.shake` mirror the edges. Check them at peak displacement.
- If the catalog replies `semantic: "loading"`, search again later.
- If a grade is refused for missing color tags, tell the user.

## Beyond this guide

This guide is a starting point, not a limit. Invent your own effects, movements, looks and techniques, and combine the tools in ways not described here.
