<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>Edit local video with an AI agent. Give feedback right on the frame.</strong></p>
<p align="center">
  <a href="https://github.com/Moriae1337/ClipFlow/raw/refs/heads/main/docs/assets/clipflow-in-action.mp4">Watch Ride to Orbit · 1:04</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#connect-an-agent">Connect an agent</a> &nbsp; · &nbsp;
  <a href="docs/README.md">Documentation</a>
</p>

[![Watch Ride to Orbit. Pip flips a skateboard over a neon highway.](docs/assets/clipflow-motion.jpg)](https://github.com/Moriae1337/ClipFlow/raw/refs/heads/main/docs/assets/clipflow-in-action.mp4)

**[▶ Watch Ride to Orbit · 1:04](docs/assets/clipflow-in-action.mp4)** · English dialogue · [English captions](docs/assets/clipflow-in-action.vtt)

> Bring in the roar on ignition.

Pause on the flash in **ClipFlow Live**, draw on the frame and attach the engine sound. Your agent gets the timing, the drawing and the sound together. It can move the cue, render a new cut and check the result. Play both versions in sync to decide which one to keep.

ClipFlow connects your agent to local footage, audio and an editable timeline through [MCP](#connect-an-agent). Save a custom effect with its code, settings and preview. Build a [shared library](docs/guide.md#shared-asset-directories) of sounds, graphics and style references. [Agent Memory](docs/guide.md#agent-memory) carries preferences you approve into the next project.

## Inside the film

| Time | What to watch for |
| --- | --- |
| **00:00** | Pip asks for a ride to space. Watch a skateboard flip turn into a 3D drift. |
| **00:05** | The agent spots a freeze, removes 24 duplicate frames and checks the join. |
| **00:10** | A [tracked mask](docs/effect-reference.md) lets a real skater pass in front of Pip and the title. |
| **00:14** | [Save Deep Glow](docs/custom-vfx.md#save-a-project-package), apply it to Tokyo lights and carry a grading rule into another shot. |
| **00:22** | Hear the engines with and without the music. Agents with audio input can listen. Others can inspect levels and timing. |
| **00:31** | The roar comes in late. Compare versions, mark the frame in Live and hear the correction at **00:39.5**. |
| **00:43** | See which sections of an earlier edit ClipFlow could reuse. |
| **00:47** | Follow the dance from [Blender](docs/blender.md) animation to [HyperFrames](docs/hyperframes.md) graphics, impact sounds and liftoff. |

<details>
<summary>How we made the film, measurements and footage credits</summary>

ClipFlow assembled and mixed the film. The Live scenes are screen recordings. The timing bars, library confirmation and render log are animated explanations. We created Pip and the car in Blender and used original music, dialogue and sound effects.

- **Shot repair.** We inserted a one-second freeze in a 24 fps shot. ClipFlow flagged 25 still frames including the original. After the agent kept one and removed 24, the check found no remaining still interval. An intentional hold can trigger the same check.
- **Compositing.** SAM 2 tracked the skater. The foreground covers both the 3D animation and the type. The mint line in the replay shows the mask boundary. Deep Glow spreads highlights at five scales.
- **Sound.** We used BandIt to isolate the engine sound and trimmed a third of a second before its main attack. We deliberately delayed the first cue by 0.60 seconds. The revision aligns it with the first frame of the engine shot, 3.000 seconds into our launch excerpt. The waveform in the audio input demonstration is a separate eight-second voice sample.
- **Review and reuse.** The four-way comparison shows versions of the launch. The cache example comes from a separate 84-second edit in which ClipFlow reused eight of ten sections. The dance shows three passes of the same animation.

**Footage** · Mixkit supplied the [half-pipe](https://mixkit.co/free-stock-video/skater-doing-skate-tricks-on-a-half-pipe-track-1370/), [Tokyo skyline](https://mixkit.co/free-stock-video/atop-the-city-of-tokyo-at-night-4455/), [night drive](https://mixkit.co/free-stock-video/timelapse-of-a-car-driving-through-the-city-at-night-50990/) and [surf](https://mixkit.co/free-stock-video/surfer-catching-a-wave-form-above-1075/) shots under its [Free License](https://mixkit.co/license/). We cropped, retimed and graded excerpts of [NASA’s Artemis II launch footage](https://science.nasa.gov/svs/artemis-ii-launch-live/). Mark Malanoski of Global Science and Technology, Inc. edited the source compilation. NASA does not endorse ClipFlow.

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
