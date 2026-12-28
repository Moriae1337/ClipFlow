<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>A video editing harness for AI agents</strong></p>

Bring your own agent. ClipFlow gives it tools to inspect local footage, edit a timeline, mix sound and check the rendered result through the [Model Context Protocol (MCP)](#connect-an-agent). Your agent makes the editing decisions. You review the cut and decide what to keep.

## From a prompt to a reviewed cut

After you [connect ClipFlow](#connect-an-agent), open your footage folder in Codex or Claude Code. Try a short request with a moving shot and a music track.

> Use ClipFlow to cut an eight-second race. Fix the freeze, add a position counter and show me a preview in Live.

The agent can inspect frames, locate beats and build a timeline. In **ClipFlow Live**, pause on a frame, press **M**, mark the change and save with **Enter**. Back in the same agent conversation, ask for a revision.

> Read my Live note. Move the engine sound to the marked frame, add light trails on each pass and keep the first version for comparison.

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

## What changes for an agent using ClipFlow?

> Boost the light trails on both passes. Leave the rest of the race alone.

We timed the same revision on a nine-second race. Both versions ran the same Python effect on the same footage. Without ClipFlow, the agent's script sent every frame to FFmpeg. With ClipFlow, it passed the previous render and the two changed ranges to `EditSources.render`.

| Agent workflow | Work on the second render | Median time |
| --- | --- | ---: |
| Standalone Python and FFmpeg | Redrew and encoded all 270 frames | 0.802 s |
| Python with ClipFlow | Rebuilt 76 frames and reused 194 across eight sections | 0.541 s |

ClipFlow also checked one frame in each reused section. All eight section files matched the originals byte for byte. A standalone agent could implement its own cache. This test measures the render step only. It tells us nothing about model speed, token use or creative quality.

<details>
<summary>Reproduce the race test</summary>

After installation, run the [benchmark](benchmarks/revision.py) with a clip of at least 270 frames. Choose footage with bright highlights during both passes so the trails are visible.

```sh
uv run --no-sync python -m benchmarks.revision path/to/race.mp4
```

The script prepares the first 270 frames at 640 × 360 and plays them at 30 fps. It changes frames 67–107 and 150–184, counting from zero. The first render, source decoding and audio are outside the timer. Both paths use x264 at CRF 14 with the veryfast preset. Our test used 16 threads and alternated run order over [five runs per path](benchmarks/race.csv). Results depend on the footage and hardware. Separate encodes can differ at section boundaries.

</details>

<details>
<summary>Archived comparison with After Effects 2025</summary>

These are **full 1080p exports** on the same RTX 3050 Ti laptop. The table shows median seconds, with the faster time in bold. After Effects used GPU acceleration. ClipFlow used its NVIDIA path.

| Scene | Duration | After Effects 2025 | ClipFlow |
| --- | ---: | ---: | ---: |
| Zoom, glow and blur | 9 s | 9.3 | **3.9** |
| RGB split and vignette | 9 s | 10.0 | **4.5** |
| Gaussian blur | 9 s | **8.2** | 16.5 |
| Shake and motion blur | 9 s | 7.1 | **5.2** |
| Three layers | 9 s | 24.1 | **16.7** |
| Plain cuts | 30 s | 21.9 | **13.2** |
| Mixed edit | 30 s | 25.9 | **14.6** |

The [archived measurements](benchmarks/exports.csv) include ranges and run counts. We excluded warmups and a later blur test recorded under load. The effects were matched by eye and checked for image differences. Their implementations and outputs differ, so these timings apply only to the tested scenes and versions.

</details>

## Install and run

Use Python 3.10 or later and [uv](https://docs.astral.sh/uv/). Put FFmpeg and FFprobe on your PATH. The base installation includes Live and the MCP server.

```sh
git clone https://github.com/Moriae1337/ClipFlow.git
cd ClipFlow
uv sync --locked
uv run --no-sync clipflow live
```

Drop a video into the window or press **Ctrl+O**. ClipFlow keeps a playback copy and leaves the original untouched. Press **Space** to play, **←** or **→** to step, and **M** to draw and write a note. Press **Enter** to save it. **F1** opens the full shortcut list.

## Connect an agent

ClipFlow provides editing tools over the Model Context Protocol (MCP). Use a compatible client such as Codex or Claude Code. Choose an existing workspace containing your media. It can be separate from this checkout.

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

Open that workspace in your client and ask for a first cut. To review the same project manually, run `uv run --no-sync clipflow live --project /absolute/path/to/your/edit` from the checkout.

**Notes stay local until your agent checks them.** Ask it to read Live comments and publish a revision. Press **N** to see replies, **C** to compare cuts, **W** to wipe between them and **Shift+C** to add more versions.

To check the local MCP server, run `clipflow doctor --workspace /absolute/path/to/your/edit`.
Add `--full` to check local models, GPU availability and output access. Use `--require-model sam` to require a model or `--video clip.mp4` to check image and audio delivery. The command prints JSON and exits with status 1 if a check fails.

## Working with local media

- Preview a short passage before exporting. Transitions can link adjacent shots, so changing one shot can require rendering its neighbors again.
- Check what your agent sends to its provider and only run scripts you trust.
- Ask the agent for `project_context(guide_for="docs")` to list the built-in rendering topics.

### Looking up fields

Use `project_context(guides=["@motion", "@layers"])` for clip timing, transitions, masks and effects.
Other sets cover project plans (`@picture`), sound (`@audio`), effect parameters (`@effects`) and
comparisons (`@audition`). Each index lists fields and types. For exact constraints and descriptions,
request the full action with `project_context(guide_for="compose_layers", action="add")`.

## Development

Read the [package map](clipflow/README.md). Import directly from the defining module. Update imports in saved scripts when modules move.

```sh
uv run --no-sync ruff check .
uv run --no-sync python -m pytest -q --capture=sys -m core
```

Measure local MCP guide latency and response lengths with
`uv run --no-sync python -m benchmarks.agent_overhead`. The first request for each guide shares a server
with the earlier requests. Field indexes and full action schemas contain different levels of detail.
Character counts measure text size. Provider token counts and costs depend on the client and model.

Add `--video path/to/clip.mp4 --starts 0 30 60` for a 90-second or longer clip. The benchmark checks
that automatic and serial decoding produce identical 18-frame overviews at each start time and
alternates which mode runs first.

`uv run --no-sync python -m benchmarks.render_check` compares looking at a render in separate calls with asking
for the same frames, sync and levels through `check` in the `export_edit` call. It requires identical evidence.

[Packaging](packaging/README.md) · [MIT license](LICENSE)
