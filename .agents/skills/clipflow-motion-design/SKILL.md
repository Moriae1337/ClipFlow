---
name: clipflow-motion-design
description: Motion design in ClipFlow - titles, captions, logos, charts, backgrounds and other 2D animation with HyperFrames, 3D with Blender, and placing or changing them in a video. Use whenever an edit needs graphics.
---

# Motion design

Find existing graphics with MCP `edit_visuals.catalog`. In Python, `import clipflow as cf` and use `edit = cf.Edit(fps=fps)` for the cut.

Decide what the graphic says, where it stands in the frame, when it appears and when it leaves.

Read [clipflow-performance](../clipflow-performance/SKILL.md) before building procedural graphics.

## 1. Deliver a finished file

Make the graphic with whatever suits it and hand over a file. Use HyperFrames for titles and 2D, Three.js or GLSL for stylized and short 3D, Blender for realistic 3D. Your own renderer is fine too.

- **With transparency:** a MOV with straight alpha in PNG, FFV1, QuickTime Animation or ProRes 4444, or a PNG for a still. WebM with alpha is not accepted.
- **Full frame:** an opaque MP4 or MOV.
- **Fit:** the size and frame rate of the edit, the exact number of frames, no sound.
- **Source:** keep the scene, its files and the render command in `output/work/<edit-name>/`, so a later change starts from them.
- **Repeatable:** a frame depends only on time. Give randomness a fixed seed. Keep text, colors and timing as parameters at the top.

Place it with `edit.overlay` and a `blend_mode`.

## 2. Work fast

1. Look at 2-3 still frames before any full render: entrance, middle, exit.
2. Check movement on a small draft that skips frames. Fewer frames save more time than fewer pixels.
3. Render the full size once. After a fix, render only the changed frames.

## 3. HyperFrames

Run its commands with the `command` from `clipflow doctor` under `context.features.hyperframes`. `hyperframes catalog` lists ready blocks and `hyperframes add` adds one. Start your own from `cf.create_graphics_scene` and write the animation in HTML, CSS and GSAP. `hyperframes check` finds errors, `hyperframes snapshot` shows frames.

Move only `transform` and `opacity`: anything else lays the page out again on every frame.

## 4. Blender

Start from `cf.create_graphics_scene` and write your own artwork in `scene.py`. To change something, edit the script and render again. EEVEE with 32 samples is the fast default. Use Cycles for glass, mirrors and bounced light, without denoising, and raise the samples if you see noise. Look at 2-3 frames again after switching. `render.use_persistent_data = True` keeps the scene between frames.

## 5. Three.js, GLSL and canvas

Fast for stylized 3D, particles, glows, energy and backgrounds. Reflections and soft light look simpler than in Blender. The page needs one `<canvas>` of the output size and `window.draw = frame => {...}`, counting from 0:

```python
import clipflow as cf

size = dict(width=1920, height=1080, fps=24, duration_frames=48)
cf.render_page(".", "output/work/intro/glow.html", "output/work/intro/look", stills=[0, 20, 47], **size)
cf.render_page(".", "output/work/intro/glow.html", "output/work/intro/glow.mov", **size)
```

A `.mov` keeps transparency, an `.mp4` is opaque. In Three.js set `alpha: true`. In GLSL multiply the color by its alpha. Three.js is not installed with ClipFlow: keep a copy beside the page.

- **Three.js:** draw repeated objects with one `InstancedMesh`. Create nothing inside `draw`.
- **GLSL:** leave a loop as soon as the ray hits or goes too far. Compute heavy, unchanging parts once into a texture.

## 6. Render directly

Run only scenes you wrote or read, with the user's permission to execute code. Neither program is on PATH: `clipflow doctor` gives the start of each command as `command` under `context.features.hyperframes` and `context.features.blender`. Put it in place of `<hyperframes>` and `<blender>`, and start it with `&` in PowerShell.

HyperFrames, inside the scene folder:

```sh
<hyperframes> render --format mov --fps 24 --output ../title.mov
```

Blender, for a `scene.py` from `cf.create_graphics_scene`. Give absolute paths and create the output folder first. `params.json` holds the `parameters` that `cf.create_graphics_scene` returned:

```sh
<blender> --python scene.py -- --parameters C:/edit/params.json --output C:/edit/look --mode preview --frames 1,24,48 --scale-percent 50
<blender> --python scene.py -- --parameters C:/edit/params.json --output C:/edit/title --mode final
ffmpeg -framerate 24 -start_number 1 -i C:/edit/title/frames/frame_%06d.png -c:v png -pix_fmt rgba C:/edit/title.mov
```

After a fix, run `--mode preview --frames` with only the changed frames and the `title` output, without `--scale-percent`. It replaces those pictures. Then run `ffmpeg -y` again.

Check transparency: YMIN must fall below 255 and YMAX must rise above 0.

```sh
ffmpeg -v error -i title.mov -vf "format=rgba,alphaextract,signalstats,metadata=print:file=-" -an -f null -
```

For a standalone MOV, keep the scene and its files separately.

## 7. Check

Look at the entrance, middle and exit in the video. Package a reusable graphic locally with `cf.library.save_graphics_overlay(".", "title", media="title.mov", title="Title", description="Transparent title", tags=["title"])`. Share through the [Library offer](../clipflow-editing/references/python.md#reuse-in-the-library).

## Beyond this guide

This guide is a starting point, not a limit. Invent your own styles, movements and techniques.
