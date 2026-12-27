<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>Edit local video with an AI agent. Give feedback right on the frame.</strong></p>
<p align="center">
  <a href="docs/assets/clipflow-in-action.mp4">Watch the demo · 1:25</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#connect-an-agent">Connect an agent</a> &nbsp; · &nbsp;
  <a href="docs/README.md">Documentation</a>
</p>

[![Watch From brief to liftoff. The 3D rocket from the film floats against a star field.](docs/assets/clipflow-flight.jpg)](docs/assets/clipflow-in-action.mp4)

**[▶ Watch the launch trailer come together](https://github.com/Moriae1337/ClipFlow/raw/refs/heads/main/docs/assets/clipflow-in-action.mp4)** · English audio · [Captions](docs/assets/clipflow-in-action.vtt) · [Footage courtesy of NASA](https://science.nasa.gov/svs/artemis-ii-launch-live/)

Give your agent a folder of footage and a brief. It can find a spoken line, cut shots to music, isolate a sound and build a 3D sequence. Then it can check its own work against the previous cut and fix a mistake without rendering every shot again.

Open **ClipFlow Live** to draw on a frame, attach a sound to a note or compare up to four revisions in sync. You can also review a video without an agent.

## Try an edit

> Cut a 15-second launch trailer. Start with the quietest shot. Put ignition on the first downbeat and keep the engine roar when the music drops out. Show me two versions of the sky grade.

| In the demo | What you can do |
| --- | --- |
| **00:04** · Find the moment | Start with a brief, browse shots and search by filename, time or transcribed dialogue. Loop a selection and step through it one frame at a time. |
| **00:16** · Hear the difference | Listen to a music and engine mix, then to the effects track [BandIt](docs/dialogue-controls.md) pulled from it. |
| **00:22** · Review audio two ways | A model with audio input can listen through a compatible client. A model without it can still check levels and locate pauses. Watch the playhead cross a 310 ms gap. |
| **00:30** · Shape motion and color | See [RIFE](docs/onnx.md) create 41 frames for a half-speed shot, then compare the original sky with the grade. |
| **00:38** · Direct a revision | Draw on a frame. See how the agent fixes an early cut under a title, then zoom into four versions in sync. |
| **00:54** · Build a personal library | Attach just the useful part of a sound to a note. Preview [effects](docs/vfx-discovery.md) and [add assets you can reuse](docs/guide.md#shared-asset-directories). |
| **01:02** · See what changed | Follow the render log to see which two sections needed work and which eight came straight from the cache. |
| **01:07** · Build the finale | Assemble a rocket in [Blender](docs/blender.md), animate type in [HyperFrames](docs/hyperframes.md) and see how long a repeat request took. |
| **01:17** · Watch the result | See the finished launch sequence cut to the score. |

<details>
<summary>How we made the demo</summary>

We recorded ClipFlow Live in a sample project with four versions of the same launch. ClipFlow cut and mixed the film. We built the 3D rocket in Blender and animated the graphics in HyperFrames. The two English voices, score and engine effect were created for this demo.

- **Sound.** At 00:16, BandIt separates a mix we made from the music and engine effect. At 00:22, the waveform shows the isolated eight-second voice clip. Its peak was −6.2 dBFS. ClipFlow found a quiet interval from 4.40 to 4.71 seconds at a −42 dBFS threshold. Measurements help with timing and levels. They can’t tell you whether the voice sounds natural.
- **Agent review.** The comparison at 00:43 uses frames from two real exports of the previous 84-second cut. At 01:14.74 in the first export, the camera had already changed while the title was fading. The agent extended the shot and compared the same instant again.

We cropped, retimed and graded excerpts of [NASA’s Artemis II launch footage](https://science.nasa.gov/svs/artemis-ii-launch-live/). Mark Malanoski of Global Science and Technology, Inc. edited the source compilation. NASA does not endorse ClipFlow.

</details>

![Four launch grades at the same moment in ClipFlow Live](docs/assets/clipflow-compare.png)

**Two more edits to try**

- “Keep the rocket bright while you darken the sky.” With [SAM 2.1](docs/effect-reference.md), mark the rocket on one frame and track its outline through the shot. If the mask drifts, correct it from that frame onward.
- “Use the pacing and grain from my last trailer.” Save a [reusable style](.agents/skills/clipflow-styles/SKILL.md) with a reference clip and links to your effects and sounds. Apply it to new footage with your agent.

## Quick start

![The media library in ClipFlow Live with a preview of ignition](docs/assets/clipflow-live.png)

Install [uv](https://docs.astral.sh/uv/) and put FFmpeg and FFprobe on your PATH. The base install includes the desktop player and the MCP server. See the [platform guide](docs/guide.md#editing-through-mcp) for Windows, macOS and Linux requirements, Python 3.10+ and optional packages.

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

[Claude Code setup](docs/guide.md#claude-code) · [Agent workflow](docs/codex-edit-workflow.md) · [Project files and settings](docs/guide.md) · [MCP reference](docs/mcp.md)

## Keep the next pass fast

Two measurements from making this demo show where ClipFlow can save time.

| What we asked for | What happened on this machine |
| --- | --- |
| Revise the library search and the shot behind the title in the earlier 84-second edit | ClipFlow rendered two sections and **reused 8 of 10**. |
| Request the same 240-frame, 1280 × 720 Blender scene twice | The first request took **255.6 seconds**. The second returned the cached render in **2.5 seconds**. |

These are elapsed times for two calls with identical settings, including tool overhead. Changing the scene requires a fresh render.

- **Change one shot.** With [render reuse](docs/compact-efficiency.md#render-reuse-and-precision) enabled, unchanged independent sections can come from the workspace cache. A transition that links shots can make them render together.
- **Test a short passage.** Compare timing, dialogue or a visual treatment before exporting the whole edit. [Inspect several shots at once](docs/compact-efficiency.md#inspect-several-shots).
- **Reuse what you like.** Keep local model weights and personal assets across projects. Save recurring preferences in [Agent Memory](docs/guide.md#agent-memory).
- **Choose where work runs.** Local processing and [optional model downloads](docs/onnx.md) are separate from your agent and online providers. Check what your client sends to its service. Only enable [graphics scripts](docs/hyperframes.md#graphics-trust) you trust.

## Development

Read the [package map](clipflow/README.md) and [editing architecture](docs/agent-editing-architecture.md). Import from the module that defines a name. The old module paths in `clipflow.moved` support saved effects and installed launchers only.

```sh
uv run --no-sync python -m pytest -q --capture=sys -m core
```

[Offline verification and full suite](docs/guide.md#offline-verification) · [Performance checks](docs/editor-performance.md) · [Contributing skills](docs/skill-authoring.md) · [MIT license](LICENSE)
