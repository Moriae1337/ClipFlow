<h1 align="center">
  <img src=".github/assets/clipflow-header.svg" width="100%" alt="ClipFlow">
</h1>
<p align="center">
  <strong>Video and audio tools for coding agents</strong><br>
  ClipFlow gives Codex, Claude Code and Gemini the tools and skills to isolate a subject,<br>
  retime a shot, separate dialogue from music and build custom effects in Python.
</p>
<p align="center">
  <a href="#toolkit">Toolkit</a> ·
  <a href="#skills">Skills</a> ·
  <a href="#clipflow-live">Live</a> ·
  <a href="#install"><strong>Get started</strong></a> ·
  <a href="clipflow/setup/INDEX.md">API examples</a>
</p>

<p align="center">
  <a href=".github/assets/clipflow-intro.mp4">
    <img src=".github/assets/clipflow-intro.webp" width="720" alt="ClipFlow Live showing a race, a note drawn on a frame and two versions playing side by side">
  </a>
</p>
<p align="center"><a href=".github/assets/clipflow-intro.mp4">▶ Watch the demo with sound (1 min)</a></p>

## Toolkit

Your agent uses four **MCP tools** to find assets, prepare media and get feedback. It combines the results in a **Python** script you can inspect, rerun and change.

| MCP tool | What your agent can do |
| --- | --- |
| `edit_visuals` | Track a subject with a mask, interpolate frames for slow motion, compare upscalers or find an overlay. |
| `prepare_audio` | Separate dialogue, music and effects, find a spoken line with word timings or search local sounds by description. |
| `search_online` | Search Openverse, Pixabay and Freesound or generate a voice-over through a connected service. |
| `review_edit` | Send a version to Live, read notes with the marked frames and offer reusable components for your Library. |

Some tools need [local models or online services](#optional-extras). Your agent can use the built-in Python effects and sounds without downloading models.

### Combine tools in Python

> Keep the car in color. Fade the rest of the shot to black and white over 12 frames.

The agent can use `edit_visuals` to get a mask for the car, then read it with `cf.mask_frames`. The function below takes a BGR frame and an 8-bit mask. White selects the car, so inverting the mask applies the effect to the background.

```python
import numpy as np

import clipflow as cf


def fade_background(frame: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    """Fade the background over frames 0 through 11."""
    saturation = max(0.0, 1.0 - n / 11)
    faded = cf.fx.grade(frame, saturation=saturation)
    return cf.fx.blend(frame, faded, 255 - mask)
```

| Python API | What it provides |
| --- | --- |
| [`cf.fx`](clipflow/picture/effects/basic.py) | 10 picture effects including glow, shake, motion blur and grain. Apply them to a whole frame or a masked region. |
| [`cf.sfx`](clipflow/sound/effects.py) · [`cf.afx`](clipflow/sound/processing.py) | 10 sound effects and 5 processors for recordings, including compression, delay and reverb. |
| [`cf.Edit`](clipflow/agent/edit.py) | Render a frame function with a finished audio mix. Reuse cached frames when only part of the shot changes. |
| [`cf.library`](clipflow/agent/library.py) | Package custom effects, sounds and graphics locally. Choose which ones to keep in your shared Library. |

[Try a complete two-shot script](.agents/skills/clipflow-picture/SKILL.md#5-effects) · [See MCP calls and Python examples](clipflow/setup/INDEX.md)

## Skills

ClipFlow installs six skills in your project. Each is a Markdown guide your agent can consult while it works.

| Skill | A decision it helps the agent make |
| --- | --- |
| [Picture](.agents/skills/clipflow-picture/SKILL.md) | Does the mask still follow the subject after a speed change? |
| [Sound design](.agents/skills/clipflow-sound-design/SKILL.md) | How far should the music dip under a quiet line? |
| [Motion design](.agents/skills/clipflow-motion-design/SKILL.md) | Does the title need a 2D animation in HyperFrames or a 3D scene in Blender? |
| [Editing](.agents/skills/clipflow-editing/SKILL.md) | Where should the shot end so the action reads clearly? |
| [Styles](.agents/skills/clipflow-styles/SKILL.md) | Which choices from a reference should carry over to the next project? |
| [Performance](.agents/skills/clipflow-performance/SKILL.md) | Which frames need to be redrawn after a revision? |

**Agent Memory** carries preferences you approve across projects. You can edit the rules or turn memory off in Live settings.

## ClipFlow Live

Pause on a frame, press **M** and circle the object you mean. Add a note and press **Enter**. When you ask your agent to read it, it gets both the clean frame and your drawing.

<p align="center">
  <img src=".github/assets/clipflow-live.jpg" width="800" alt="A car circled in ClipFlow Live with a note asking for light trails on the pass">
</p>

Press **C** to play two versions in sync. Press **W** to wipe between them and check the edges of a mask or the timing of an effect.

<details>
<summary><strong>Live shortcuts and launch command</strong></summary>

| Key | What it does |
| --- | --- |
| **Space**, **←**, **→** | Play, step one frame |
| **M** | Draw and write a note |
| **N** | Notes and the agent's replies |
| **C**, **W** | Compare versions, wipe between them |
| **D** | History of changes |
| **Ctrl+L** | Library |
| **Ctrl+,** | Settings |
| **F1** | All shortcuts |

To open Live yourself, run this command from the `ClipFlow` folder.

```sh
uv run --no-sync clipflow live --project /path/to/my-video
```

</details>

## Install

You'll need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/), FFmpeg and a coding agent such as [Codex](https://developers.openai.com/codex), [Claude Code](https://code.claude.com/docs) or Gemini. Allow about 1 GB for ClipFlow before adding models.

<details>
<summary><strong>Install prerequisites on Windows</strong> (PowerShell)</summary>

```powershell
winget install Git.Git
winget install astral-sh.uv
winget install Gyan.FFmpeg
```

Open a new terminal afterwards so it can find them.

</details>
<details>
<summary><strong>Install prerequisites on macOS</strong> (Homebrew)</summary>

```sh
brew install git uv ffmpeg-full
echo 'export PATH="$(brew --prefix ffmpeg-full)/bin:$PATH"' >> ~/.zshrc
```

Use `ffmpeg-full`. The plain `ffmpeg` formula lacks filters that ClipFlow needs. Open a new terminal afterwards.

</details>
<details>
<summary><strong>Install prerequisites on Linux</strong> (Ubuntu or Debian)</summary>

```sh
sudo apt install git ffmpeg curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal afterwards.

</details>

```sh
git clone https://github.com/Moriae1337/ClipFlow.git
cd ClipFlow
uv sync --locked
uv run --no-sync clipflow live --check
```

Every line of the check should say `ok`. Keep the cloned folder in place. Your agent starts the MCP server from there.

## Connect your agent

Create a separate project folder for your footage and audio. Open a terminal **in that folder** and run the command for your agent. Replace both example paths with full paths on your computer.

- `ClipFlow` is the folder you cloned. It contains the `clipflow-mcp` executable.
- `my-video` is your project folder. Pass it to `--workspace`.

<details>
<summary><strong>Codex</strong></summary>

```powershell
# Windows
codex mcp add clipflow "--" "C:\path\to\ClipFlow\.venv\Scripts\clipflow-mcp.exe" --workspace "C:\path\to\my-video"
```

```sh
# macOS and Linux
codex mcp add clipflow -- /path/to/ClipFlow/.venv/bin/clipflow-mcp --workspace /path/to/my-video
```

Codex keeps one `clipflow` entry for all projects. Run the command again with the new folder when you start another video.

</details>

<details>
<summary><strong>Claude Code</strong></summary>

```powershell
# Windows
claude mcp add clipflow "--" "C:\path\to\ClipFlow\.venv\Scripts\clipflow-mcp.exe" --workspace "C:\path\to\my-video"
```

```sh
# macOS and Linux
claude mcp add clipflow -- /path/to/ClipFlow/.venv/bin/clipflow-mcp --workspace /path/to/my-video
```

</details>

<details>
<summary><strong>Gemini and other clients</strong></summary>

Add this entry to the client's MCP configuration. On Windows the command ends in `.venv/Scripts/clipflow-mcp.exe`. Forward slashes work there too.

```json
{
  "mcpServers": {
    "clipflow": {
      "command": "/path/to/ClipFlow/.venv/bin/clipflow-mcp",
      "args": ["--workspace", "/path/to/my-video"]
    }
  }
}
```

| Client | File in your video folder |
| --- | --- |
| [Antigravity](https://antigravity.google/docs/mcp/?tab=cli) | `.agents/mcp_config.json` |
| [Gemini CLI](https://geminicli.com/docs/tools/mcp-server/) | `.gemini/settings.json` |
| Claude Code, shared with a team | `.mcp.json` |

</details>

Start a new agent session in the video folder. On its first start ClipFlow adds editing skills and short project instructions there. It keeps files you have edited. Set `CLIPFLOW_SKILLS=0` to skip this.

### Try it on a clip

Put a video in the project folder and replace `race.mp4` with its filename. This example uses only the built-in effects.

> Use ClipFlow to make two previews of the first five seconds of race.mp4. Keep the first in color and gradually fade the second to black and white. Keep the audio identical. Save the Python script and show both versions in Live.

For a second pass, mark a subject in Live and ask the agent to [keep it in color](#combine-tools-in-python). That step uses the optional SAM 2 model.

## Optional extras

Open **Settings** in Live (**Ctrl+,**) to check what’s installed, download models, choose a program or add a key.

| Extra | What it adds |
| --- | --- |
| **SAM 2** | Cut out people and objects, put text behind them |
| **RIFE**, **FILM** | Smooth slow motion |
| **BandIt**, **Demucs** | Separate voice, music and effects |
| **CLAP** | Find local sound effects by description |
| **MiniLM** | Find visual effects and overlays by description |
| **Real-ESRGAN** · **AnimeVideo v3** · **RealBasicVSR** | Compare upscaling and restoration on a sample before processing a whole shot |
| **Whisper** | Turn speech into timed text. First run `uv sync --locked --extra whisper` in the `ClipFlow` folder |
| **[Blender](https://www.blender.org/)** | 3D scenes, titles and physics |
| **HyperFrames** | Animated titles and motion graphics. Needs [Node.js](https://nodejs.org/) |
| **ElevenLabs**, **Fish Audio**, **Gemini** | Voice-over, with your own API key |
| **Openverse** | Search for sound effects without an API key |
| **Pixabay**, **Freesound** | Stock footage and sounds, with your own API key |

Online voice-over and stock services send requests to their providers. ClipFlow stores API keys in your system's credential store when available.

## Your files and privacy

Rendering and local models run on your computer. Your agent may send frames, sound or text to its provider. Check the provider's terms before using private footage and review the scripts your agent asks to run.

Keep your source files and the Python script for revisions. Back up the project folders you need alongside them.

| Project folder | Contents |
| --- | --- |
| `output/mcp/` | Prepared media |
| `output/work/` | Scripts and working files |
| `output/live/` | Versions for review |
| `output/final/` | Finished exports delivered with `cf.deliver` |

## Troubleshooting

<details>
<summary><strong>Check your installation and resolve common issues</strong></summary>

Run this command from your `ClipFlow` folder.

```sh
uv run --no-sync clipflow doctor --workspace /path/to/my-video
```

Add `--full` to test the models, the graphics card and access to the output folder.

| Problem | What to do |
| --- | --- |
| `uv` or `ffmpeg` is not found | Open a new terminal. On macOS check the `PATH` line from the install step. |
| The agent does not see ClipFlow | Use full paths, start a new session and look at the agent's MCP list with `/mcp`. |
| The agent works in the wrong folder | Check the `--workspace` path in its configuration. |
| The agent ignores a note | Save the note with **Enter**, then ask the agent to read it. |
| Live should open by itself, or never | Change **Settings → General → Live on new edits**. |

</details>

<details>
<summary><strong>Update ClipFlow</strong></summary>

Close Live and your agent, then run this from the `ClipFlow` folder. If you use Whisper, add `--extra whisper` to the second command.

```sh
git pull
uv sync --locked
```

</details>

## Development

Start with the [package map](clipflow/README.md). The [API examples](clipflow/setup/INDEX.md) cover MCP calls and Python scripts, and the [packaging guide](packaging/README.md) covers installers.

```sh
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync python -m pytest -q --capture=sys
```

This checkout also has optional end-of-turn reminders for [Codex](.codex/hooks.json), [Claude Code](.claude/settings.json) and [Antigravity](.agents/hooks.json).

[MIT license](LICENSE)
