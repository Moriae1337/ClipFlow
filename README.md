<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>Edit local video with an AI agent. Give feedback right on the frame.</strong></p>
<p align="center">
  <a href="https://github.com/Moriae1337/ClipFlow/raw/refs/heads/main/docs/assets/clipflow-in-action.mp4">Watch Tokyo to Orbit · 2:29</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#connect-an-agent">Connect an agent</a> &nbsp; · &nbsp;
  <a href="docs/README.md">Documentation</a>
</p>

[![Play Tokyo to Orbit. Pip dances above Tokyo at night.](docs/assets/clipflow-motion.jpg)](https://github.com/Moriae1337/ClipFlow/raw/refs/heads/main/docs/assets/clipflow-in-action.mp4)

**[▶ Watch Tokyo to Orbit · 2:29](docs/assets/clipflow-in-action.mp4)** · English narration · [English captions](docs/assets/clipflow-in-action.vtt)

> Take me from the streets of Tokyo to orbit. Hit ignition on the beat.

ClipFlow lets an AI agent inspect your footage, edit picture and sound, then check its work. In this film the agent finds a rocket ignition at **3.100 seconds** in the source and places it at **2:16.833** in the cut. You can change the timing, replace the sound or draw a correction right on the frame in **ClipFlow Live**.

Keep the parts you like. Save a custom effect with its code, settings and preview. Add your own sounds and style references to the library. [Agent Memory](docs/guide.md#agent-memory) carries editing preferences you approve into future projects.

## Inside the film

| Time | What to watch for |
| --- | --- |
| **00:00** | Pip sets the brief. The agent asks for timestamped frames over MCP and matches the flash to the music. |
| **00:22** | Compare a small moving crop with and without AI upscaling before processing the whole shot. |
| **00:27** | Pick the skater from six clips, remove 24 repeated frames and check the join. |
| **00:37** | Compare [interpolated motion](docs/time-map-interpolation.md) at quarter speed, then cut to a Blender drift with four camera angles. |
| **00:42** | Hear the [engine stem](docs/dialogue-controls.md) without the music. Agents with audio input can listen. Others can inspect levels and pauses. |
| **00:56** | Listen as wheels, a shutter, a rush of air and an impact enter on separate layers. |
| **01:01** | Spot the missing sleeve. Watch the agent repair the [mask](docs/effect-reference.md), add two delayed silhouettes and slip type behind the dancer. |
| **01:23** | [Save Deep Glow](docs/custom-vfx.md#save-a-project-package), reuse it on Tokyo lights and browse the [shared library](docs/guide.md#shared-asset-directories). |
| **01:35** | See a saved color preference applied to a surf shot. |
| **01:41** | Compare four cuts in sync, draw on a frame and attach the sound you want. Then compare an early cut with its correction. |
| **01:55** | See which sections ClipFlow reused and how it handles [Blender](docs/blender.md) scenes and [HyperFrames](docs/hyperframes.md) titles. |
| **02:10** | Watch one dance change across three passes. The agent retimes the moves to the beat, adds color trails, then lands the punches with sound and light. |
| **02:16.833** | Hear the last impact give way to the rocket engines on the beat. |

<details>
<summary>How we made the film, measurements and footage credits</summary>

ClipFlow assembled and mixed the film. It combines recordings of Live with animated explanations of the edit plan, effect settings and review decisions. We built Pip and the drift in Blender, used HyperFrames for motion graphics and created original narration, music and transition sounds for the film.

- **Shot repair.** We inserted a one-second freeze into a 24 fps skate shot. ClipFlow flagged 25 still frames including the original. After the agent kept one and cut 24, the check found no remaining still interval. Intentional holds can also trigger this check.
- **Motion and detail.** The film shows two seconds of a five-second slow-motion test. We stretched 1.25 seconds of driving footage to quarter speed. RIFE supplied 145 intermediate frames for the full test. The separate upscale test compares Lanczos and Real-ESRGAN on 75 frames of the same 192 × 128 crop at 3×.
- **Animation.** Pip shifts weight, throws two punches, spins and lands. We animated the joints in Blender, timed the four accents to the score and added HyperFrames graphics and SoundGen effects. The version labels describe successive edits of the same animation.
- **Sound.** The displayed eight-second voice sample peaked at −6.2 dBFS. ClipFlow measured a quiet interval from 4.40 to 4.71 seconds at a −42 dBFS threshold. Measurements help with timing and levels. They cannot tell you whether a voice sounds natural.
- **Effects.** A second mask restores the sleeve that tracking missed. The effect uses poses from four and eight frames earlier. Five scales of bloom soften the colored trails while the foreground stays sharp.
- **Review and reuse.** Two exports of an earlier 84-second launch cut show the title at the same instant. Extending the shot fixes the premature camera change. A render log from that project shows eight of ten sections reused. On this machine the 240-frame Blender scene took 255.6 seconds on the first request and 2.5 seconds to retrieve with identical settings. These timings describe one run.
- **Models.** ClipFlow integrates third-party tools including SAM 2, RIFE, BandIt and Real-ESRGAN. The audio callouts also point to optional Whisper transcription, Demucs separation and CLAP sound search.

**Footage** · Mixkit supplied the [dance](https://mixkit.co/free-stock-video/ballerina-dancing-on-a-dark-background-40934/), [half-pipe](https://mixkit.co/free-stock-video/skater-doing-skate-tricks-on-a-half-pipe-track-1370/), [skate bowl](https://mixkit.co/free-stock-video/a-skater-in-a-skate-bowl-1362/), [sports car](https://mixkit.co/free-stock-video/a-red-sports-car-traveling-along-a-curvy-asphalt-road-52427/), [Tokyo skyline](https://mixkit.co/free-stock-video/atop-the-city-of-tokyo-at-night-4455/), [aerial view](https://mixkit.co/free-stock-video/tokyo-aerial-time-lapse-4309/), [night drive](https://mixkit.co/free-stock-video/timelapse-of-a-car-driving-through-the-city-at-night-50990/), [sparks](https://mixkit.co/free-stock-video/flames-and-sparks-684/), [surf](https://mixkit.co/free-stock-video/surfer-catching-a-wave-form-above-1075/) and [mountain](https://mixkit.co/free-stock-video/aerial-view-around-a-snowy-mountain-51673/) shots under its [Free License](https://mixkit.co/license/). We cropped, retimed and graded excerpts of [NASA’s Artemis II launch footage](https://science.nasa.gov/svs/artemis-ii-launch-live/). Mark Malanoski of Global Science and Technology, Inc. edited the source compilation. NASA does not endorse ClipFlow.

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
