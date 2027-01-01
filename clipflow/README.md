# ClipFlow package map

Paths are relative to this directory. Start with [the Python exports](__init__.py) for edit scripts,
[cli.py](cli.py) for `clipflow doctor`, or [agent/mcp/server.py](agent/mcp/server.py) for MCP commands.

| Package | Responsibility | Start here |
| --- | --- | --- |
| [agent/](agent/) | Compose features for scripts and MCP | `edit.py` for Python cuts, `library.py` for reusable assets, `project.py` for the frame format and delivery, `client.py` for MCP sessions, `live_launch.py` for the player, `mcp/server.py` for the public tools, `mcp/routes.py` and `mcp/workflow.py` for their handlers |
| [editing/](editing/) | Find spoken lines, render edits and retime shots | `lines.py`, `script_render.py`, `retiming.py` |
| [picture/](picture/) | Read footage, retime shots, apply effects, masks and overlays | `rendering/`, `effects/`, `segmentation/layer_masks.py`, `overlays/catalog.py`, `graphics/authoring.py` |
| [sound/](sound/) | Transcribe speech, find sounds, narrate and separate audio | `effects.py` and `processing.py` for the basic sets, `audio.py` for reading and writing, `search/search.py`, `speech/transcripts.py`, `speech/narration.py`, `separation/separate.py` |
| [live/](live/) | Play and review published edits | `window/` for UI, `session.py` for requests, `edits/` for versions, `review/` for notes |
| [setup/](setup/) | Configure services, models and project skills | `settings.py`, `features.py`, `models.py`, `api_keys.py`, `agents.py` |
| [core/](core/) | Share data formats and paths | `contracts/`, `workspace.py` |

## How one edit runs

1. [agent/mcp_server.py](agent/mcp_server.py) starts MCP. [agent/mcp/server.py](agent/mcp/server.py) registers tools with a shared workspace.
2. [agent/edit.py](agent/edit.py) renders the script's frames through [script_render.py](editing/script_render.py). Keep the script for revisions. [sound/speech/transcripts.py](sound/speech/transcripts.py) transcribes dialogue only when `prepare_audio.lines` requests it.
3. [retiming.py](editing/retiming.py) retimes or reframes shots for `edit_visuals.prepare_video`. Clips use `timeline_start` and `timeline_end` in seconds. [EditPlan](core/contracts/plan.py) converts each boundary to a frame relative to the in-point.
4. The script mixes sound itself with FFmpeg or NumPy.
5. [live/edits/versions.py](live/edits/versions.py) publishes the result to Live.
   [window/storage.py](live/window/storage.py) schedules idle compaction and restores via
   [edits/segments.py](live/edits/segments.py). Each archive owns its recipe and all block
   names. Hard links share bytes across versions without a global reference counter.

## Where to make a change

| Task | Files |
| --- | --- |
| Change how an edit gets its size, rate and quality | `agent/project.py` |
| Offer or start the Live window | `agent/live_launch.py`, `agent/mcp/workflow.py` |
| Route MCP calls or change agent guidance | `agent/mcp/routes.py`, `agent/mcp/advice.py` |
| Find connected agents, install project skills or change agent memory | `setup/agents.py`, `setup/agent_memory.py` |
| Change the size and rate picker in Live | `live/window/player/controls.py`, `live/edits/edit_format.py` |
| Read video metadata or inspect color | `picture/rendering/stream_info.py`, `picture/rendering/color.py` |
| List effects or apply a saved one | `picture/effects/single_frame.py`, `picture/effects/custom_library.py`, `picture/effects/custom_runtime.py` |
| Change the ten basic effects or sounds | `picture/effects/basic.py`, `sound/effects.py` |
| Search overlays and images | `picture/overlays/catalog.py`, `picture/overlays/files.py` |
| Time, stream or blend overlays | `picture/overlays/blending.py` |
| Retime and crop shots | `picture/rendering/clip_renderer.py` |
| Interpolate frames or enlarge a picture | `picture/rendering/enhance/` |
| Track an object or store its masks | `picture/segmentation/layer_masks.py`, `picture/segmentation/mask_store.py` |
| Find Blender or HyperFrames | `picture/graphics/tools.py` |
| Select an ONNX execution provider | `core/onnx_runtime.py` |
| Search or index sounds | `sound/search/search.py`, `sound/search/index.py`, `sound/search/clap.py` |
| Trace a Live interaction | `live/window/main.py`, then `player/` for the picture, `strips/` for notes and changes, `panels/` for Library, Projects and Settings; `live/session.py` for requests |
| Track published files or delete a project | `live/edits/versions.py`, `live/edits/projects.py`, `live/edits/project_files.py` |
