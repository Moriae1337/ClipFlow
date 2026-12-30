<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>Your coding agent can edit video.</strong></p>
<p align="center">
  <a href="#install">Install</a> ·
  <a href="#connect-your-agent">Connect your agent</a> ·
  <a href="#make-your-first-edit">First edit</a> ·
  <a href="#optional-extras">Optional extras</a> ·
  <a href="#troubleshooting">Troubleshooting</a>
</p>

<p align="center">
  <a href=".github/assets/clipflow-intro.mp4">
    <img src=".github/assets/clipflow-intro.webp" width="720" alt="ClipFlow intro: an agent cuts a race, a note is drawn in Live, and two versions play side by side">
  </a>
</p>
<p align="center"><a href=".github/assets/clipflow-intro.mp4"><strong>▶ Watch the intro with sound (1 min)</strong></a></p>

ClipFlow gives Codex, Claude Code and Gemini the tools to edit video on your computer. You describe the cut in chat. The agent edits the footage, mixes the sound and checks the result. You review it in **ClipFlow Live** and draw on any frame that needs a change.

- **Edit by asking.** There is no timeline to learn.
- **Point at the problem.** Draw on a frame, write a note and the agent reads it.
- **Compare versions.** Play two cuts side by side, in sync.
- **Reuse your work.** Save effects, overlays and sounds in a Library shared by all your projects.

## Install

You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/), FFmpeg and one agent: [Codex](https://developers.openai.com/codex), [Claude Code](https://code.claude.com/docs) or Gemini. ClipFlow takes about 1 GB of disk space.

**1. Install the tools**

<details open>
<summary><strong>Windows</strong> (PowerShell)</summary>

```powershell
winget install Git.Git
winget install astral-sh.uv
winget install Gyan.FFmpeg
```

Open a new terminal afterwards so it can find them.

</details>
<details>
<summary><strong>macOS</strong> (Homebrew)</summary>

```sh
brew install git uv ffmpeg-full
echo 'export PATH="$(brew --prefix ffmpeg-full)/bin:$PATH"' >> ~/.zshrc
```

Use `ffmpeg-full`. The plain `ffmpeg` formula lacks filters that ClipFlow needs. Open a new terminal afterwards.

</details>
<details>
<summary><strong>Linux</strong> (Ubuntu or Debian)</summary>

```sh
sudo apt install git ffmpeg curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal afterwards.

</details>

**2. Install ClipFlow**

```sh
git clone https://github.com/Moriae1337/ClipFlow.git
cd ClipFlow
uv sync --locked
```

**3. Check it**

```sh
uv run --no-sync clipflow live --check
```

Every line should say `ok`. Keep the `ClipFlow` folder where it is, because your agent will start ClipFlow from there.

## Connect your agent

Make a folder for your video and put the footage in it. Open a terminal **in that folder** and run the command for your agent. Replace both example paths with your own full paths.

**Claude Code**

```powershell
# Windows
claude mcp add clipflow "--" "C:\path\to\ClipFlow\.venv\Scripts\clipflow-mcp.exe" --workspace "C:\path\to\my-video"
```

```sh
# macOS and Linux
claude mcp add clipflow -- /path/to/ClipFlow/.venv/bin/clipflow-mcp --workspace /path/to/my-video
```

**Codex**

```powershell
# Windows
codex mcp add clipflow "--" "C:\path\to\ClipFlow\.venv\Scripts\clipflow-mcp.exe" --workspace "C:\path\to\my-video"
```

```sh
# macOS and Linux
codex mcp add clipflow -- /path/to/ClipFlow/.venv/bin/clipflow-mcp --workspace /path/to/my-video
```

Codex keeps one `clipflow` entry for all projects. Run the command again with the new folder when you start another video.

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

## Make your first edit

**1. Ask for a cut.** Name the length, the mood and anything that must stay.

> Use ClipFlow to cut a 20-second trailer from race.mp4 with song.mp3. Put the passes on the beat and keep the engine sound.

**2. Review it in ClipFlow Live.** The agent offers to open Live when the edit starts. You can also ask for it at any time.

<p align="center">
  <img src=".github/assets/clipflow-live.jpg" width="800" alt="ClipFlow Live with a car circled on a paused frame and the note: Add light trails on the pass">
</p>

Pause on a frame, press **M**, draw on the picture, write what should change and press **Enter**.

**3. Ask for the next version.**

> Read my notes in Live and make a new version.

Notes stay on your computer until the agent reads them, so ask for it in chat. Then press **C** to compare the two versions.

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

To open Live yourself, run this from the `ClipFlow` folder:

```sh
uv run --no-sync clipflow live --project /path/to/my-video
```

## Optional extras

Basic editing works without these. Open **Settings** in Live (**Ctrl+,**) to download a model, choose a program or add a key.

| Extra | What it adds |
| --- | --- |
| **SAM 2** | Cut out people and objects, put text behind them |
| **RIFE**, **FILM** | Smooth slow motion |
| **BandIt**, **Demucs** | Separate voice, music and effects |
| **CLAP** | Find sounds by description |
| **Whisper** | Turn speech into timed text. First run `uv sync --locked --extra whisper` in the `ClipFlow` folder |
| **[Blender](https://www.blender.org/)** | 3D scenes, titles and physics |
| **HyperFrames** | Animated titles and motion graphics. Needs [Node.js](https://nodejs.org/) |
| **ElevenLabs**, **Fish Audio**, **Gemini** | Voice-over, with your own API key |
| **Pixabay**, **Freesound** | Stock footage and sounds, with your own API key |

Models run on your computer. A graphics card makes them faster. Voice-over and stock services are online. API keys go to your system's credential store when one is available.

**Agent Memory** carries editing preferences you approve into later projects. Edit its rules or turn it off in Settings.

## Your files and privacy

- ClipFlow leaves your original footage untouched. New files go to the `output` folder of your project.
- Your agent may send frames, sound or text from your video to its provider. Check that provider's terms before you use private footage.
- Agents can write and run scripts. Review what yours asks to run.

## Troubleshooting

**Check the installation and your project.** Run this from the `ClipFlow` folder:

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

**Update ClipFlow.** Close Live and your agent, then run this from the `ClipFlow` folder. If you use Whisper, add `--extra whisper` to the second command.

```sh
git pull
uv sync --locked
```

## Development

Read the [package map](clipflow/README.md) first. The [API examples](clipflow/setup/INDEX.md) cover MCP calls and Python scripts, and the [packaging guide](packaging/README.md) covers installers.

```sh
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync python -m pytest -q --capture=sys -m core
```

This checkout also has optional end-of-turn reminders for [Codex](.codex/hooks.json), [Claude Code](.claude/settings.json) and [Antigravity](.agents/hooks.json).

[MIT license](LICENSE)
