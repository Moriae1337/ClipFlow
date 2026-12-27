<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>Edit local video with an AI agent. Give feedback right on the frame.</strong></p>
<p align="center">
  <a href="docs/assets/clipflow-in-action.mp4">Watch the demo · 1:24</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#connect-an-agent">Connect an agent</a> &nbsp; · &nbsp;
  <a href="docs/README.md">Documentation</a>
</p>

[![Watch ClipFlow in action. The Live player shows launch footage, shot thumbnails and a preview of ignition.](docs/assets/clipflow-live.png)](docs/assets/clipflow-in-action.mp4)

**[▶ Watch the launch trailer come together](https://github.com/Moriae1337/ClipFlow/raw/refs/heads/main/docs/assets/clipflow-in-action.mp4)** · English audio · [Captions](docs/assets/clipflow-in-action.vtt) · [Footage courtesy of NASA](https://science.nasa.gov/svs/artemis-ii-launch-live/)

Give your agent a folder of footage and a brief. It can find a spoken line, cut shots to music, isolate a sound, add titles and publish a first pass. Open **ClipFlow Live** to draw on a frame, attach a sound to a note or compare up to four revisions in sync. You can also review a video without an agent.

## Try an edit

> Cut a 15-second launch trailer. Start with the quietest shot. Put ignition on the first downbeat and keep the engine roar when the music drops out. Show me two versions of the sky grade.

| In the demo | What you can do |
| --- | --- |
| **00:04** · Find a shot | Browse the shots and songs used across versions. Search by filename, time or transcribed dialogue. |
| **00:10** · Get the timing right | Step one frame at a time, loop a selection and hear how a cut lands against the music. |
| **00:16** · Try a look | Preview [effects](docs/vfx-discovery.md) on a loop. Toggle the effect on a paused frame before committing to a render. |
| **00:23** · Build your library | Bring your own sounds and overlays. Select part of a waveform and attach just that range to a note. [Set up shared and project folders](docs/guide.md#shared-asset-directories). |
| **00:29** · Separate a mix | Hear BandIt pull engine noise out of a music mix. [Compare dialogue and effects](docs/dialogue-controls.md) before replacing the original. |
| **00:35** · Shape the picture | Slow the launch to half speed with RIFE, then compare the sky before and after grading. [Explore local models](docs/onnx.md). |
| **00:42** · Direct the next pass | Draw an arrow, drag a wipe across two versions, then zoom into the same detail on four cuts. |
| **00:57** · Revisit a decision | Reopen a project, replay changes or return to the version where a note was written. |
| **01:04** · Set up the next edit | Pick shared asset folders, reuse local models and choose the export size in Live. |
| **01:11** · Finish the cut | Watch the animated title and the final sequence. Build [motion graphics in HyperFrames](docs/hyperframes.md) or [3D scenes in Blender](docs/blender.md). |

<details>
<summary>How we made the demo</summary>

We recorded ClipFlow Live in a sample project with four versions of the same launch. ClipFlow cut and mixed the walkthrough. HyperFrames animated the labels and titles. We generated the narration, score and engine sound for the demo. At 00:29, you hear music mixed with the engine effect, followed by the effect BandIt separated from that mix.

We cropped, retimed and graded excerpts of [NASA’s Artemis II launch footage](https://science.nasa.gov/svs/artemis-ii-launch-live/). Mark Malanoski of Global Science and Technology, Inc. edited the source compilation. NASA does not endorse ClipFlow.

</details>

![Four launch grades at the same moment in ClipFlow Live](docs/assets/clipflow-compare.png)

**Two more edits to try**

- “Keep the rocket bright while you darken the sky.” With [SAM 2.1](docs/effect-reference.md), mark the rocket on one frame and track its outline through the shot. If the mask drifts, correct it from that frame onward.
- “Use the pacing and grain from my last trailer.” Save a [reusable style](.agents/skills/clipflow-styles/SKILL.md) with a reference clip and links to your effects and sounds. Apply it to new footage with your agent.

## Quick start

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

For the final revision of this demo, we changed the library search and the shot behind the title. ClipFlow reused **8 of 10 video blocks** from the previous render.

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
