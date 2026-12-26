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
| `core/` | Shared base: data formats in `core/contracts/`, files and paths |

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
   holds the separate ones for overlays, color, frames and sound accents.
3. `source/preparation.py` finds the shots and the speech once per video.
4. `editing/cut/song_plan.py` checks the chapters, `editing/cut/agent_cut.py` makes and checks the cut (timing in `cut_attempt.py`, the answer in `cut_report.py`).
5. `picture/rendering/renderer.py` renders the draft, `editing/project/project_render.py` the full project.
6. `live/versions.py` publishes the finished version to the player.

## I want to change...

| What | Where |
|---|---|
| A tool, its text or its options | `agent/mcp/tools/`; the operations behind them are in `agent/mcp/actions/`, their list in `agent/mcp/routes.py` |
| How cuts land on the music | `editing/cut/sequence_timing.py` |
| Notes the agent gets after a cut | `editing/cut/cut_notes.py` |
| Which line is spoken and when | `editing/dialogue/` |
| How an effect looks | `picture/rendering/raster/draw_lights.py`, its settings in `core/contracts/effects/lights.py`; the same pair for the others |
| The list of effects and their search | `picture/effects/search/` |
| Effects written in Python | `picture/effects/python/` |
| Saved edit styles | `editing/styles.py` |
| Color | `picture/rendering/grade.py` |
| Masks | `picture/segmentation/` |
| Running exported ONNX models, choice of card | `core/onnx_runtime.py`; which are installed, `setup/exported.py` |
| Volume, ducking, sound processing | `sound/mix/` |
| Sound search and library | `sound/sfx/` |
| Review rounds, comments and drawings the agent gets | `agent/edit_workflow.py`, `agent/workflow_live.py` |
| What the agent is told: at the start and at each step | `agent/mcp/instructions.py`, `agent/mcp/advice.py` |
| Size and frame rate of an edit | `agent/edit_defaults.py`; what the user picks in the player is in `live/edit_format.py`, moving a project to another rate in `editing/project/project_rate.py` |
| Agent Memory: the user's rules for every edit | `setup/taste.py` |
| The player window | `live/window/main.py` lays it out and opens versions; `player.py`, `comments.py`, `changes.py`, `formats.py`, `files.py`, `fullscreen.py` and `keyboard.py` beside it do the rest, side panels are in `live/window/panels/` |
| Loudness on the seek rail | `live/soundtrack.py`; drawn in `live/window/panels/notes.py` |
| Projects: the list, deleting one | `live/projects.py`; which working files go with it is in `live/project_files.py` |

`sdk.py` is for edit scripts, and `moved.py` keeps former module names working.
