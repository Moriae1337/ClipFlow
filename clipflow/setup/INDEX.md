# Editing with MCP and Python

Use project-relative paths. Replace sample times, frame numbers and pixel coordinates with measured values.

## MCP

Search the Library, prepare media and request Live feedback. In skills, `tool.action` means
`tool(action="action", options={...})`.

- **Segment a subject** with `edit_visuals(action="segment", options={"video":"shot.mp4","start_frame":0,"duration_frames":24,"seed_frame":0,"box":[20,10,90,70],"sheet":true})`. Box order is left, top, right, bottom.
- **Slow 0.5 seconds to 1 second** with `edit_visuals(action="prepare_video", options={"fps":24,"plan":{"timeline_end":1,"clips":[{"asset_path":"shot.mp4","source_start":0,"source_end":0.5,"timeline_start":0,"timeline_end":1,"speed":0.5,"interpolation":"rife"}]}})`.
- **Separate stems** with `prepare_audio(action="separate", options={"path":"song.wav","start":0,"end":2,"model":"demucs"})`.
- **Find overlays and images** with `edit_visuals.catalog`. Filter by `scope="project"`, `scope="personal"` or `types=["overlay"]`.
- **Review a cut** with `review_edit(action="workflow", options={"op":"publish","video":"output/work/night/cut.mp4","why":"Tightened intro"})`.
  Read comments with `op="feedback"`. Package reusable components locally with `cf.library` before publishing.
  Publishing already checks for Library candidates. Use `op="offer"`
  for a standalone preview. After the user chooses, pass `op="library"`, the returned `offer_id`
  and their `selection` of `"all"`, numbered items such as `[1, 3]` or `"skip"`.

## Python

Run saved scripts from the project root. Use Python for cuts, compositing, effects, audio mixing and export.
Use the silent MP4 from `prepare_video` as a source. Keep its plan for revisions.
Use `cf.effect_index()` to find callable effects. Apply `cf.fx` to frames, generate sounds with
`cf.sfx` and process recordings with `cf.afx`. Mix tracks with FFmpeg or NumPy.
Read saved segmentation with `cf.mask_frames(edit.workspace, mask_id)`.

Start with the [two-shot script](.agents/skills/clipflow-picture/SKILL.md#5-effects). It uses
`import clipflow as cf` and `cf.Edit(fps=24)`. The script defines
`draw(n)` to return one BGR uint8 image per script frame. The call to `edit.render` saves the video.
Each render applies the active edit's Live size and FPS. Cuts and draw indices stay at the script rate.
The encoder repeats or drops frames and scales to fill, cropping centrally when the aspect ratio changes.
Use `cf.frame_format(edit.workspace, "shot.mp4")` to design the composition and motion at the target format.
Check subject placement and titles in every shot after a change of aspect ratio.
For previews, prefer `edit.render_live(draw, frames, why="Hold the final shot from 2s for readability.")`.
Pass `title` only to start a new edit. Use the returned `video` for review or delivery.
This path keeps no work MP4 or part cache. Identical managed Live versions share bytes when
hard links are supported. Never edit a Live file in place. Export an independent copy before editing.
Live keeps the latest two snapshots as MP4 files. After four seconds of idle time it can
archive older managed snapshots with shared blocks if the projected saving is at least 20%.
Open those versions in Live or export them with cf.deliver. For a backup, copy the entire
output/live directory including hidden .cfv-* folders and .versions.json. These are project
data. Never clean them as a render cache. Use a separate delivered MP4 for external programs.
Keep the script for revisions. For a disposable preview with its own new path, pass
`keep_parts=False` to `edit.render`. Leave caching on for edits you plan to revise.
Pass `audio="mix.wav"` for a finished mix. Use `ws = edit.workspace` or `cf.open_workspace()` outside a cut.
Deliver the verified file directly or use `cf.deliver(ws, video, filename)`.

See [Python examples](.agents/skills/clipflow-editing/references/python.md) for masks, audio and the Library.
