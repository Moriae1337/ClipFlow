# Script examples

Use the `ws` workspace from INDEX.md. Import each named module before calling it.

## Library

Search first. Ask the user before saving anything. Recheck the saved item from a new project.

- Use `clipflow.sdk.index_assets(".", op="next")` for pending overlay previews and `op="save", items=items` for descriptions. Search custom folders with `clipflow.picture.overlays.local_overlays.LocalOverlays(ws, ["custom_assets"]).search("light leak", 1, 10)`.
- For reusable sounds use `clipflow.sdk.render_sfx_draft`, `save_sfx_generator` and `checkout_sfx_source`. Put audio processors in `audio-effects/` under `clipflow.core.paths.library_root()` or `.clipflow-library/`.
- For motion and color presets use `clipflow.editing.components.save(ws, preset)`. For a style use `clipflow.sdk.save_style(".", name="Night", style="style.md")`.
- For a saved effect use `from clipflow.picture.effects import custom_recipes` and `custom_recipes.load_custom(ws, key, frames=6, as_stack=True)`. For an original stack, after approval, use `saved = custom_recipes.save_custom(ws, name="Impact", fps=30, frames=6, stack=stack)` and `custom_recipes.publish_visual(ws, {"recipe_id": saved["id"], "description": "Short impact shake", "tags": ["impact"]})`.
- See [effect controls](../../clipflow-picture/references/effect-controls.md) and [Python rendering](../../clipflow-performance/references/python-rendering.md).

## Direct Python calls

- Compare shot effects with `clipflow.sdk.audition(".", "shot.mp4", 0, 6, intent="fast zoom")`. For selected overlays pass `candidates` and `catalog_page` together.
- From `clipflow.picture.segmentation` import `layer_masks`. Use `layer_masks.registry(ws).list_masks()` for versions and `layer_masks.inspect_frame(ws, "mask_id", 3, 1)` for two PNGs.
- Inspect color with `clipflow.agent.media_tools.analyze_color(ws, "shot.mp4", [0.5])` and motion with `clipflow.sound.sfx.sound_cues.shot_cues(ws, "shot.mp4", 0, 1)`.
- For a project use `from clipflow.agent.project import render_project, deliver`. Preflight with `render_project(ws, "project.json")`, then pass `render=True`. Keep approved audio locks.
- Publish a finished MP4 via `review_edit(action="workflow", options={"op":"publish","video":"output/work/edit/cut.mp4","why":"Tightened intro"})` for Live feedback. Deliver directly or use `deliver(ws, "output/work/edit/cut.mp4", "edit.mp4")`.
