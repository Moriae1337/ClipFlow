# Where things are

| Folder | What it does |
|---|---|
| `agent/` | Commands the agent calls. **Start reading here** |
| `source/` | Understands the video and the song: shots, speech, colors, beats |
| `editing/` | Plans, cuts and checks the edit |
| `picture/` | Everything seen: rendering, effects, masks, titles, overlays, Blender |
| `sound/` | Everything heard: mix, sound effects, voice-over, separation |
| `live/` | The ClipFlow Live player |
| `setup/` | Settings, API keys, model downloads and the skills copied into video projects |
| `core/` | Shared data formats in `core/contracts/`, plan readers in `core/plans.py`, files and paths |

Larger folders are divided by topic:

| Folder | Inside |
|---|---|
| `agent/` | `mcp/tools/` what the agent sees, `mcp/actions/` what those tools run |
| `source/` | `scenes/` shots and motion, `dialogue/` speech, `music/` the song, `catalog/` what is already known |
| `editing/` | `cut/` plan and timing, `dialogue/` spoken lines, `review/` looks at sources and renders, `project/` the full render |
| `picture/` | `rendering/` frames, `effects/` the effect library, `animation/` effects over time, `segmentation/` masks, `graphics/`, `blender/`, `overlays/`, `trials/` comparisons |
| `sound/` | `mix/` tracks and levels, `sfx/` sound effects; voice-over is `narration.py`, separation is `bandit.py` |
| `live/` | `window/` the window itself, `window/panels/` its side panels |

## How one edit runs

1. `agent/mcp_server.py` starts the server. `agent/mcp/server.py` puts together the tools the agent sees.
2. `agent/jobs.py` runs the commands of one edit and remembers what the agent looked at. `agent/media_tools.py`
   holds the separate ones for overlays, color and frames.
3. `source/preparation.py` finds the shots and the speech once per video.
4. `editing/cut/song_plan.py` checks the chapters, `editing/cut/agent_cut.py` makes and checks the cut (timing in `cut_attempt.py`, the answer in `cut_report.py`).
5. `editing/project/preview.py` renders the draft, `editing/project/project_render.py` the full project.
   Sound accents on finished video use the same path via `sound/mix/accents.py`.
   All three mix an `AudioTimeline` in `sound/mix/mix_render.py`. `sound/sound_timeline.py` builds the default tracks from the cut.
6. `live/versions.py` publishes the finished version to the player.

## I want to change...

| What | Where |
|---|---|
| A tool, its text or its options | `agent/mcp/tools/`; the operations behind them are in `agent/mcp/actions/`, their list in `agent/mcp/routes.py` |
| How cuts land on the music | `editing/cut/sequence_timing.py` |
| Notes the agent gets after a cut | `editing/cut/cut_notes.py` |
| Which line is spoken and when | `editing/dialogue/` |
| How an effect looks | [Effect settings and drawing](#effect-settings-and-drawing) |
| Inspect, extract or batch-apply project effects | [project_effects.py](editing/project/project_effects.py) |
| Apply animation to frames or render a video | [animation_video.py](picture/rendering/animation_video.py) |
| The list of effects and their search | `picture/effects/search/` |
| Effects written in Python | `picture/effects/python/` |
| Saved edit styles | `editing/styles.py` |
| Color | `picture/rendering/grade.py` |
| Masks | `picture/segmentation/` |
| Running exported ONNX models, choice of card | `core/onnx_runtime.py`; which are installed, `setup/exported.py` |
| Volume, ducking, sound processing | `sound/mix/` |
| Sound search and library | [sound_search.py](sound/sfx/sound_search.py) for queries, [indexing/](sound/sfx/indexing/) for audio analysis, storage and ranking |
| Review rounds, comments and drawings the agent gets | `agent/edit_workflow.py` |
| What the agent is told: at the start and at each step | `agent/mcp/advice.py` |
| Size and frame rate of an edit | `agent/edit_defaults.py`; what the user picks in the player is in `live/edit_format.py`, moving a project to another rate in `editing/project/project_revision.py` |
| Agent Memory: the user's rules for every edit | `setup/taste.py` |
| The player window | `live/window/main.py` owns versions, files and format. Playback, full screen and keys live beside it. For review see `panels/notes.py` and `panels/changes_panel.py` |
| Loudness on the seek rail | `live/soundtrack.py`; drawn in `live/window/panels/notes.py` |
| Projects: the list, deleting one | `live/projects.py` includes the working files that belong to each edit |

Use [sdk.py](sdk.py) for edit scripts and `clipflow doctor` in [cli.py](cli.py) for local MCP diagnostics.

## Effect settings and drawing

| Effect | Settings | Drawing |
|---|---|---|
| Gradients, patterns and noise | [generators.py](core/contracts/effects/generators.py) | [draw_generators.py](picture/rendering/raster/draw_generators.py) |
| Wipes and surface transitions | [transition_effects.py](core/contracts/effects/transition_effects.py) | [draw_transitions.py](picture/rendering/raster/draw_transitions.py) |
| Warps and meshes | [warps.py](core/contracts/effects/warps.py) | [draw_warps.py](picture/rendering/raster/draw_warps.py) |
| Lights | [lights.py](core/contracts/effects/lights.py) | [draw_lights.py](picture/rendering/raster/draw_lights.py) |
| Layer blending | [compositing.py](core/contracts/effects/compositing.py) | [blend.py](picture/rendering/raster/blend.py) |

[effect_sampling.py](core/contracts/effects/effect_sampling.py) handles shared parameter bounds and animation curves.
[stack_cpu.py](picture/rendering/raster/stack_cpu.py) runs the effects in order.
