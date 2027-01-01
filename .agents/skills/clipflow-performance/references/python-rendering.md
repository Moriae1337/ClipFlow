# Python rendering

Use `import clipflow as cf` in a saved script. See the [complete example](../../clipflow-picture/SKILL.md#5-effects).

## Parallel rendering

Define a top-level `draw(n)` returning a BGR uint8 frame. Keep expensive reads in a bounded cache per worker.
Pass the output rate to `edit = cf.Edit(fps=30)`. Under `if __name__ == "__main__":` call
`edit.render(draw, frames=total, output=video, cuts=cuts)`.

Use output frames for `edit.overlay`, even on a trimmed shot.
Apply a streaming overlay inside its context in increasing frame order. Group dependent frames in
`together=[(start, end)]`. All ranges include the start and exclude the end.

For a revision, write to a new path with `base` set to the previous video. Include affected ranges and
transition tails in `changed`. Use `changed=[]` for an audio-only revision. Omit it to redraw everything.
Check `redrawn` in the report and inspect the changed passage and its boundaries.

## Saved effects

A reusable effect defines `render(frame, context, params)`. Its input and result are premultiplied float32 RGBA.
The saved file runs in a restricted worker. Inside that file, use
`from clipflow import VFXParams` and define `class Params(VFXParams):`
for controls. The context includes `frame`, `frame_count`, `width`, `height` and `fps`.

To package locally use `library = cf.library.CustomVFXLibrary()` and
`saved = library.save("ripple", source="ripple.py", preview="ripple.mp4", name="Ripple", description="Rings spread from a hit", tags=["water"])`.
Share through the [Library offer](../../clipflow-editing/references/python.md#reuse-in-the-library).

Apply it with `cf.effect(image, "ripple", frame=n, frame_count=total)`. Review other authors' source first.
The user approves each external effect once with `clipflow vfx-trust allow`.
