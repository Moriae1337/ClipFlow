<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>A video editing harness for AI agents</strong></p>

Bring your own agent. ClipFlow gives it tools to inspect local footage, edit a timeline, mix sound and check the rendered result through the [Model Context Protocol (MCP)](#connect-an-agent). Your agent makes the editing decisions. You review the cut and decide what to keep.

## From a prompt to a reviewed cut

After you [connect ClipFlow](#connect-an-agent), open your footage folder in Codex, Claude Code or Gemini through Antigravity. Try a short request with a moving shot and a music track.

> Use ClipFlow to cut an eight-second race. Fix the freeze, add a position counter and show me a preview in Live.

The agent can inspect frames, locate beats and build a timeline. In **ClipFlow Live**, pause on a frame, press **M**, mark the change and save with **Enter**. Back in the same agent conversation, ask for a revision.

> Read my Live note. Move the engine sound to the marked frame, add light trails on each pass and keep the first version for comparison.

Use `prepare_audio(action="lines", options={"video":"source.mp4","include_details":true})` for dialogue and word timestamps. The first request transcribes the source. Subsequent requests reuse the transcript. Use FFprobe to list streams and FFmpeg to extract a specific track.

Press **C** in Live to compare both cuts in sync. A model without native audio can use transcripts, beat times and level measurements. A client that supports audio can also pass a clip to the model for listening.

## How the agent checks a fix

> Fix that hitch in the turn. Keep the headlight glow.

1. **Inspect the shot.** In our 30 fps driving demo, we inserted a one-second freeze. ClipFlow's render check found 31 still frames starting at 1.40 seconds.
2. **Make the edit.** The agent kept the first frame and trimmed the 30 repeats. An intentional pause could stay in place.
3. **Check the result.** The agent ran the same check on the revised shot. The freeze was gone. You can compare both versions in sync in **ClipFlow Live**, draw on a frame and attach a sound to your note.

### What carries over

- **Reuse renders.** Tell ClipFlow which ranges changed. It can keep the other sections from the previous render.
- **Save effects.** Keep a [custom effect](.agents/skills/clipflow-performance/references/python-rendering.md#custom-effect-packages) with its code, settings and preview. In the race demo, the agent saves Slipstream once and applies it to both overtakes.
- **Build a library.** Share footage, graphics and sounds across projects. Agent Memory can carry forward editing preferences you approve.

## Install and run

Use Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Put FFmpeg and FFprobe on your PATH. On macOS use Homebrew's `ffmpeg-full`, because the plain `ffmpeg` formula lacks filters that ClipFlow needs. The base installation includes Live and the MCP server.

```sh
git clone https://github.com/Moriae1337/ClipFlow.git
cd ClipFlow
uv sync --locked
uv run --no-sync clipflow live
```

Drop a video into the window or press **Ctrl+O**. ClipFlow keeps a playback copy and leaves the original untouched. Press **Space** to play, **←** or **→** to step, and **M** to draw and write a note. Press **Enter** to save it. **F1** opens the full shortcut list.

Press **D** or click **changes** to see the project's history. Recent file events, MCP calls and SDK operations appear at the bottom with running tasks and render progress. When a version is published, expand the summary below it to see the work that preceded it. Click a version to compare it with the previous one, then click a change to jump to its place on the timeline. The journal stays local and needs no extra agent calls or messages.

While Live has a project open, Changes also shows files created, modified or deleted by plain scripts and other programs. For a standard `output/live` folder it watches the project root using native notifications. It records relative paths, file types, actions and times for recent script, media, subtitle and project data changes. Repeated writes are combined and large batches are summarized. Hidden files, caches and ClipFlow's internal output folders are skipped. File events do not publish versions or identify which program made the change.

Press **Ctrl+,** and choose **Appearance**. Click the color beside **Accent** to open the color picker, or use **Font** to change the monospace font and text size.

Lower **Background opacity** from 100% to as little as 60% to see the desktop through the interface on supported displays. Text, controls and video stay opaque. Choose a local image to reveal **Wallpaper opacity** (0–100%), which adjusts how strongly the image appears against the theme color. Both sliders preview changes as you drag and save on release. Live remembers the image path across projects, so keep the file in place. **Reset appearance** restores the defaults.

## Connect an agent

ClipFlow provides editing tools over the Model Context Protocol (MCP). Codex, Claude Code and Gemini can work in the same media workspace at the same time. Give concurrent edits different output paths to keep their renders separate. The workspace can be outside this checkout.

From the checkout, test the server with your own workspace path.

```sh
uv run --no-sync clipflow-mcp --workspace /absolute/path/to/your/edit
```

The server waits for a client on standard input. Stop the test with **Ctrl+C**. Configure your client to launch the server itself. For a client that accepts JSON, replace both paths below. On Windows the executable is `.venv/Scripts/clipflow-mcp.exe`.

```json
{
  "mcpServers": {
    "clipflow": {
      "command": "/absolute/path/to/ClipFlow/.venv/bin/clipflow-mcp",
      "args": ["--workspace", "/absolute/path/to/your/edit"]
    }
  }
}
```

Use the same executable, workspace and environment for each client. Merge the entry into any existing configuration.

| Client | Where to configure ClipFlow |
| --- | --- |
| Codex | In `~/.codex/config.toml`, set `command` and `args` under `[mcp_servers.clipflow]` using TOML. |
| Claude Code | Use the JSON above in the project's `.mcp.json` or add the server with `claude mcp add`. |
| Gemini in [Antigravity](https://antigravity.google/docs/mcp/?tab=cli) | Use `.agents/mcp_config.json` in the project or run `agy mcp add clipflow -- /absolute/path/to/clipflow-mcp --workspace /absolute/path/to/your/edit`. |
| [Gemini CLI](https://geminicli.com/docs/tools/mcp-server/) | Use the JSON above in `.gemini/settings.json`. |

Start a new session after setup. In a separate media project, the first server launch installs shared editing skills, Claude's skill files and project instructions. ClipFlow preserves existing instructions and user changes. Set `CLIPFLOW_SKILLS=0` to skip installation. Codex and Gemini share `.agents/skills`. Claude Code receives timed sound measurements in place of audio clips, so listen to the final mix yourself.

This checkout includes optional end-of-turn reminders for Live descriptions and Library offers in [Codex](.codex/hooks.json), [Claude Code](.claude/settings.json) and [Antigravity](.agents/hooks.json). Antigravity needs `node` and `uv` on PATH. A small Node.js script filters repeated model calls so only the first request of a top-level turn starts the Python tracker. The Stop hook checks for reminders. The installer leaves hook configuration to each project.

**Script-based edits.** Keep scripts and renders in `output/work/<edit-name>/`. Use ClipFlow for segmentation, stem separation and interpolation. Check picture and sound. Publish a Live revision with `review_edit(action="workflow", options={"op":"publish","video":"output/work/edit/v1.mp4","why":"Shortened opening"})`. Deliver the verified MP4 directly or use `clipflow.agent.project.deliver(ws, "output/work/edit/v1.mp4", "edit.mp4")` to copy it safely. See [INDEX.md](INDEX.md) for workspace setup. Keep the script and dependencies for revisions.

**MCP tools.** Use scripts for routine edits and final checks. Use `edit_visuals` for the catalog, masks, retiming and upscaling, and `prepare_audio` for local SFX, dialogue, stems and narration. Use `review_edit` for Live, preferences and Library offers. Online services require a separate `search_online` call.

Open that workspace in your client and ask for a first cut. To review the same project manually, run `uv run --no-sync clipflow live --project /absolute/path/to/your/edit` from the checkout.

Live stays closed by default. At the start of an edit or on its first published version, ClipFlow asks the agent to offer **Open Live** once. The chat client determines whether this appears as a button or text. You can also ask the agent to open Live later. Under **Settings → General → Live on new edits**, choose **Manual** to skip the offer or **Automatic** to launch Live on new edits. All three modes save versions.

**Notes stay local until your agent checks them.** Ask it to read Live comments and publish a revision. Press **N** to see replies, **C** to compare cuts, **W** to wipe between them and **Shift+C** to add more versions.

To check the local MCP server, run `clipflow doctor --workspace /absolute/path/to/your/edit`.
The `context.configured_agents` flags and Live settings show which client configurations ClipFlow found. Check each client's MCP status for approval and connectivity. Doctor uses the extended tool set.
Add `--full` to check local models, GPU availability and output access. Use `--require-model sam` to require a model or `--video clip.mp4` to check image and audio delivery. The command prints JSON and exits with status 1 if a check fails.

## Working with local media

- Preview a short passage before exporting. Transitions can link adjacent shots, so changing one shot can require rendering its neighbors again.
- Check what your agent sends to its provider and only run scripts you trust.
- See [INDEX.md](INDEX.md) for examples and rendering references.

### Migrating visual edits

Use `edit_visuals` for masks, the effect catalog and auditions. Use `placement="overlay"` or `category="blend"` to find blend modes. To replay a blend in a Python edit, pass the audition item's `settings` to `EditSources.overlay(**settings)`. Graphics from any program can be placed as a MOV with alpha or a PNG.

Old projects with an empty `layers` list load normally. For a nonempty list or a standalone composition, export the original with the previous version before continuing with the rendered file. Keep the source project for future changes.

## Development

Read the [package map](clipflow/README.md). Import directly from the defining module. Update imports in saved scripts when modules move.

```sh
uv run --no-sync ruff check .
uv run --no-sync python -m pytest -q --capture=sys -m core
```

[Packaging](packaging/README.md) · [MIT license](LICENSE)
