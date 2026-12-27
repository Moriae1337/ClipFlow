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

[![Watch ClipFlow turn a dancer's spin into two trails of color behind a moving title.](docs/assets/clipflow-motion.jpg)](docs/assets/clipflow-in-action.mp4)

**[▶ Watch the film · 89 seconds](https://github.com/Moriae1337/ClipFlow/raw/refs/heads/main/docs/assets/clipflow-in-action.mp4)** · English audio · [English captions](docs/assets/clipflow-in-action.vtt)

Give your agent a folder of footage and a brief. It can pick a shot, build an effect for that shot, check the result and revise the cut. In this film, it tracks a dancer across 96 frames and turns her earlier poses into two trails of color.

Open **ClipFlow Live** to draw on a frame, attach a sound to a note or compare up to four revisions in sync. You can also review a video without an agent.

## Try an edit

> Find the turn in the road. Slow it down to quarter speed and show me both versions in sync, with and without interpolation. Check the guardrail for warping before you choose.

| Jump to | What to look for |
| --- | --- |
| **00:04** · Pick a shot | The agent looks through six shots and finds the skater dropping in. |
| **00:11** · Fix a freeze | Watch the skater stop mid-ramp. The agent removes 24 repeated frames and checks the join. |
| **00:16** · Isolate a sound | Hear music and engines together, then the engine track [BandIt](docs/dialogue-controls.md) pulled from the mix. |
| **00:22** · Review with or without audio input | A model that accepts audio can listen through a compatible client. A model without audio input can still read levels and locate a 310 ms pause. |
| **00:30** · Compare slow motion | Follow the guardrail. The top view repeats frames. The bottom uses [RIFE](docs/time-map-interpolation.md) to fill in motion at the same speed. |
| **00:35** · Create an effect | A [tracked mask](docs/effect-reference.md) puts the dancer in front of the type. The agent writes an effect that brings back her poses from four and eight frames ago. |
| **00:43** · Check a revision | Compare two exports at the same instant. In the second, the agent holds the shot until the title fades. |
| **00:49** · Build the soundtrack | Hear wheels, a shutter, air and an impact enter one at a time. |
| **00:54** · Direct the next cut | Compare four versions, draw a note and browse [effects](docs/vfx-discovery.md). [Add your own assets](docs/guide.md#shared-asset-directories) to use again. |
| **00:58** · Build a library | The agent saves Deep Glow with its source, settings and a moving preview. [Save your own effects](docs/custom-vfx.md#save-a-project-package) or add sounds and style references. |
| **01:02** · Keep a preference | [Agent Memory](docs/guide.md#agent-memory) carries approved rules across projects. See how the rule about animating the Moriae logo shaped the end card. |
| **01:06** · Reuse finished work | See which eight sections were reused, then watch a rocket come together in [Blender](docs/blender.md) with titles in [HyperFrames](docs/hyperframes.md). |

<details>
<summary>How we made the film, what we measured and footage credits</summary>

ClipFlow cut and mixed the film. We combined recorded Live sessions with graphics that illustrate the agent’s decisions. The score, English narration and sound effects were created for this demo. SoundGen supplied the transition sounds.

- **Freeze test.** We inserted a one-second hold into a 24 fps skate shot. ClipFlow flagged 25 still frames, including the original. The agent kept one, removed 24 and ran the check again. No still interval remained. A deliberate hold can also trigger a flag.
- **Deep Glow.** The moving wipe at 00:39 reveals a custom Python effect. It spreads light from the colored silhouettes at five different scales. We corrected the arm mask during the turn and composited the dancer above the glow to keep her face sharp.
- **Slow motion.** Both views use the same 1.25 seconds of footage over five seconds at 30 fps. The interpolation log records 145 synthesized frames, one original and four boundary frames. RIFE, SAM 2 and BandIt are third-party models used by ClipFlow.
- **Sound.** The graph shows the isolated eight-second voice clip. Its peak was −6.2 dBFS. ClipFlow found a quiet interval from 4.40 to 4.71 seconds at a −42 dBFS threshold. Measurements help with timing and levels. They can’t tell you whether the voice sounds natural.
- **Agent review.** The comparison at 00:43 uses frames from two exports of an earlier 84-second edit. At 01:14.74 in the first export, the camera had already changed while the title was fading. The agent extended the shot and compared the same instant again.

**Footage** · Mixkit supplied the [dance](https://mixkit.co/free-stock-video/ballerina-dancing-on-a-dark-background-40934/), [half-pipe](https://mixkit.co/free-stock-video/skater-doing-skate-tricks-on-a-half-pipe-track-1370/), [skate bowl](https://mixkit.co/free-stock-video/a-skater-in-a-skate-bowl-1362/), [sports car](https://mixkit.co/free-stock-video/a-red-sports-car-traveling-along-a-curvy-asphalt-road-52427/), [surf](https://mixkit.co/free-stock-video/surfer-catching-a-wave-form-above-1075/) and [mountain](https://mixkit.co/free-stock-video/aerial-view-around-a-snowy-mountain-51673/) shots under its [Free License](https://mixkit.co/license/). We cropped, retimed and graded excerpts of [NASA’s Artemis II launch footage](https://science.nasa.gov/svs/artemis-ii-launch-live/). Mark Malanoski of Global Science and Technology, Inc. edited the source compilation. NASA does not endorse ClipFlow.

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
