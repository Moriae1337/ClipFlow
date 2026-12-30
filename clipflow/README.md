# Where things are

| Folder | What it does |
|---|---|
| `agent/` | Commands the agent calls. **Start reading here** |
| `editing/` | Plans, cuts and checks the edit |
| `picture/` | Everything seen: rendering, effects, masks, titles, overlays, Blender |
| `sound/` | Speech recognition, mixing, sound effects, voice-over and separation |
| `live/` | The ClipFlow Live player |
| `setup/` | Settings, API keys, model downloads and the skills copied into video projects |
| `core/` | Shared data formats in `core/contracts/`, plan readers in `core/plans.py`, files and paths |

Larger folders are divided by topic:

| Folder | Inside |
|---|---|
| `agent/` | `mcp/tools/` what the agent sees, `mcp/actions/` what those tools run |
| `editing/` | `dialogue/` spoken lines, `review/` looks at sources and renders, `project/` the full render |
| `picture/` | `rendering/` frames, `effects/` the effect library, `animation/` effects over time, `segmentation/` masks, `graphics/`, `blender/`, `overlays/`, `trials/` comparisons |
| `sound/` | `mix/` tracks and levels, `sfx/` sound effects; voice-over is `narration.py`, separation uses `bandit.py` and `demucs.py`, speech recognition uses `transcripts.py` and `whisper.py` |
| `live/` | `window/` the window itself, `window/panels/` its side panels, `session/` answers the window without Qt widgets, `edits/` versions, projects and their files, `review/` notes, reasons and the agent's calls, `library/` what the Library panel lists |

## How one edit runs

1. `agent/mcp_server.py` starts the server. `agent/mcp/server.py` puts together the tools the agent sees.
2. The server passes one workspace to the tools. Scripts use `agent/project.py` for preflight, dialogue
   revisions, rendering and delivery. `agent/media_tools.py` handles provider assets and color analysis.
3. `sound/transcripts.py` recognizes dialogue only when requested through `prepare_audio.lines`.
4. `editing/project/preview.py` renders the draft, `editing/project/project_render.py` the full project.
   Both mix an `AudioTimeline` in `sound/mix/mix_render.py`. `sound/sound_timeline.py` builds the default tracks from the cut.
5. `live/edits/versions.py` publishes the finished version to the player.

## Temporary files

Project renders clear intermediate shots and mux files when the render finishes or fails.
Use the same lifetime for experiment workspaces and generated frames.

```python
import os
import subprocess
import sys

from clipflow.editing.scratch import temporary_work

with temporary_work() as tmp:
    env = dict(os.environ, CLIPFLOW_CACHE_DIR=str(tmp / "cache"))
    subprocess.run([sys.executable, "experiment.py", str(tmp)], env=env, check=True)
```

Pass a workspace root to `temporary_work` when running elsewhere. Wait for workers and
save anything needed for review or another edit outside the temporary directory.
The next job in that workspace retries abandoned runs over 24 hours old under
`output/.clipflow-tmp`. It skips locked runs and leaves other output directories alone.

## I want to change...

| What | Where |
|---|---|
| A tool, its text or its options | `agent/mcp/tools/`; the operations behind them are in `agent/mcp/actions/`, their list in `agent/mcp/routes.py` |
| Which line is spoken and when | `editing/dialogue/` |
| How an effect looks | [Effect settings and drawing](#effect-settings-and-drawing) |
| Video stream metadata, display size and preview formats | [stream_info.py](picture/rendering/stream_info.py) |
| Apply animation to frames or render a video | [animation_video.py](picture/rendering/animation_video.py) |
| The list of effects and their search | `picture/effects/search/` |
| Effects written in Python | `picture/effects/python/` |
| Ten fast effects for frame scripts (`clipflow.sdk.fx`) | `picture/effects/basic.py` |
| One effect on one picture, and the index scripts read | `picture/effects/single_frame.py` |
| Saved edit styles | `editing/styles.py` |
| Color | `picture/rendering/color.py` for analysis, `picture/rendering/grade.py` for rendering |
| Masks | `picture/segmentation/` |
| Running exported ONNX models, choice of card | `core/onnx_runtime.py`; which are installed, `setup/exported.py` |
| Volume, ducking, sound processing | `sound/mix/` |
| Sound search and library | [sound_search.py](sound/sfx/sound_search.py) for queries, [indexing/](sound/sfx/indexing/) for audio analysis, storage and ranking |
| Live publications, comments and drawings | `agent/edit_workflow.py` |
| What the agent is told: at the start and at each step | `agent/mcp/advice.py` |
| Visual treatments | `picture/trials/visual_catalog.py` searches and previews treatments. `picture/trials/visual_audition.py` compares them on a shot or cut. |
| Visual overlays | `picture/rendering/overlay_sources.py` streams a single overlay for scripts and auditions. `picture/rendering/alpha_overlays.py` checks dimensions, stream format and frame timing of alpha movies. |
| Size and frame rate of an edit | `agent/project.py`; what the user picks in the player is in `live/edits/edit_format.py`, its menu in `live/window/format_picker.py`, moving a project to another rate in `editing/project/project_revision.py` |
| Agent Memory: the user's rules for every edit | `setup/taste.py` |
| MCP client configuration and project skill installation | `setup/agents.py` and `setup/project_skills.py` |
| The player window | `live/window/main.py` lays it out and follows the versions. Playback, full screen, keys, the open panel (`panel_stack.py`) and opening or saving videos (`video_files.py`) live beside it; colours are in `style.py`, icons in `icons.py`. For review see `panels/notes.py` and `panels/changes_panel.py` |
| Loudness on the seek rail | `live/soundtrack.py`; drawn in `live/window/panels/notes.py` |
| A request of the window, from click to answer | `live/session/review_session.py` routes it to the Library, Projects or Settings requests beside it |
| Which player is open, one writer at a time | `live/presence.py` |
| Lasting ids of published files | `live/edits/identity.py` |
| Exact frames of a version | `live/frame_index.py` |
| Projects: the list, deleting one | `live/edits/projects.py`; the files that belong to an edit and their removal are in `live/edits/project_files.py` |

Use [sdk.py](sdk.py) for edit scripts and `clipflow doctor` in [cli.py](cli.py) for local MCP diagnostics.

## Effect settings and drawing

| Effect | Settings | Drawing |
|---|---|---|
| Procedural matte noise | [generators.py](core/contracts/effects/generators.py) | [draw_generators.py](picture/rendering/raster/draw_generators.py) |
| Wipes and surface transitions | [transition_effects.py](core/contracts/effects/transition_effects.py) | [draw_transitions.py](picture/rendering/raster/draw_transitions.py) |
| Transforms and camera shake | [transform.py](core/contracts/effects/transform.py) | [draw_warps.py](picture/rendering/raster/draw_warps.py) |
| Flash | [lights.py](core/contracts/effects/lights.py) | [draw_lights.py](picture/rendering/raster/draw_lights.py) |
| Layer blending | [compositing.py](core/contracts/effects/compositing.py) | [blend.py](picture/rendering/raster/blend.py) |

[effect_sampling.py](core/contracts/effects/effect_sampling.py) handles shared parameter bounds and animation curves.
[stack_cpu.py](picture/rendering/raster/stack_cpu.py) runs the effects in order.
