<h1 align="center">
  <img src=".github/assets/clipflow-header.svg" width="100%" alt="ClipFlow">
</h1>
<h3 align="center">Give your AI agent a video editing studio.</h3>
<p align="center">
  <a href="#get-started"><strong>Get started</strong></a> ·
  <a href="#what-to-ask-for">What to ask for</a> ·
  <a href="#review-in-live">Review</a> ·
  <a href="#for-developers">For developers</a>
</p>

<p align="center">
  <img src=".github/assets/clipflow-guide.webp" width="100%" alt="Ask Claude Code for a teaser in your own words, watch it in ClipFlow Live, circle the title and leave a note, ask for the fix and compare both versions. Then six results side by side: one car kept in color, smooth slow motion, a vertical crop, a neon title, voice separated from music and a 3D scene.">
</p>

## Get started

You need [Claude Code](https://code.claude.com/docs), [Codex](https://developers.openai.com/codex) or Gemini. In the Claude desktop app, use the **Code** tab.

1. Put your clips and music in a folder and open that folder in your agent.
2. Paste this message. Your agent installs ClipFlow and asks before it adds anything.

   ```text
   Set up ClipFlow for this folder. Follow this guide:
   https://raw.githubusercontent.com/Moriae1337/ClipFlow/main/AGENT_SETUP.md
   ```

3. Start a new session in the same folder and ask for your video.

ClipFlow is free and takes about 1 GB. It runs on Windows, macOS and Linux.

## What to ask for

Write it the way you would tell another editor. Some requests need a free download or your own key. Your agent tells you when.

| Ask for | Extra |
| --- | --- |
| “Cut these clips to the music and add a whip transition” | None |
| “Crop it for Shorts and follow the car” | SAM 2, 214 MB |
| “Keep only the red car in color” | SAM 2, the same download |
| “Make this smooth slow motion” | RIFE, 11 MB |
| “Remove the music and keep the voice” | BandIt, 139 MB |
| “Add a neon title that slides in” | HyperFrames |
| “Build a 3D scene in space” | [Blender](https://www.blender.org/) |
| “Read this text as a voice-over” | Your ElevenLabs, Fish Audio or Gemini key |

Like an effect, a title or a sound? Ask your agent to save it to your **Library** and use it in the next video.

<p align="center">
  <a href=".github/assets/clipflow-intro.mp4">
    <img src=".github/assets/clipflow-intro.webp" width="720" alt="ClipFlow Live showing a race, a note drawn on a frame and two versions playing side by side">
  </a>
</p>
<p align="center"><a href=".github/assets/clipflow-intro.mp4">▶ Watch the demo with sound (1 min)</a></p>

## Review in Live

Live is the ClipFlow player. It opens when your agent has a version to show.

Pause, press **M** and circle what you mean. Write a note, press **Enter** and ask your agent to read it. It sees the frame and your drawing.

<p align="center">
  <img src=".github/assets/clipflow-live.jpg" width="800" alt="A car circled in ClipFlow Live with a note asking for light trails on the pass">
</p>

| Key | What it does |
| --- | --- |
| **Space** | Play or pause |
| **M** | Draw and write a note |
| **C** | Play two versions side by side |
| **Ctrl+L** | Open your Library |
| **Ctrl+,** | Settings, downloads and keys |
| **F1** | All shortcuts |

## Your files

Your original clips stay untouched. Finished videos go to `output/final/` in your folder.

Rendering and downloaded models run on your computer. Your agent may send frames, sound or text to its provider, and online voices and stock libraries receive what you request. Check their terms before you use private footage.

**Something not working?** Tell your agent:

```text
ClipFlow is not working. Use the "Fix a problem" section of this guide:
https://raw.githubusercontent.com/Moriae1337/ClipFlow/main/AGENT_EXTRAS.md
```

## For developers

ClipFlow adds an editing layer to coding agents. Agents prepare media and collect feedback through four MCP tools, then assemble the cut in a Python script you can inspect, rerun and change.

To install it by hand, follow [AGENT_SETUP.md](AGENT_SETUP.md). [AGENT_EXTRAS.md](AGENT_EXTRAS.md) covers models, titles, 3D and updates.

<details>
<summary><strong>MCP tools</strong></summary>

| Tool | What it does |
| --- | --- |
| `edit_visuals` | Track a subject with a mask, interpolate frames for slow motion, compare upscalers or find an overlay |
| `prepare_audio` | Separate dialogue, music and effects, find a spoken line with word timings or search local sounds by description |
| `search_online` | Search Openverse, Pixabay and Freesound or generate a voice-over |
| `review_edit` | Send a version to Live, read notes with the marked frames and offer components for the Library |

</details>

<details>
<summary><strong>Python API</strong></summary>

This function takes a BGR frame and a mask from `edit_visuals`, then fades everything except the subject to black and white.

```python
import numpy as np

import clipflow as cf


def fade_background(frame: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    """Fade the background over frames 0 through 11."""
    saturation = max(0.0, 1.0 - n / 11)
    faded = cf.fx.grade(frame, saturation=saturation)
    return cf.fx.blend(frame, faded, 255 - mask)
```

| API | What it provides |
| --- | --- |
| [`cf.fx`](clipflow/picture/effects/basic.py) | 10 picture effects for a whole frame or a masked region |
| [`cf.sfx`](clipflow/sound/effects.py) · [`cf.afx`](clipflow/sound/processing.py) | 10 sound effects and 5 processors for recordings |
| [`cf.Edit`](clipflow/agent/edit.py) | Renders a frame function with a finished mix and redraws only the frames that changed |
| [`cf.library`](clipflow/agent/library.py) | Packages effects, sounds and graphics for the Library |

[Complete two-shot script](.agents/skills/clipflow-picture/SKILL.md#5-effects) · [MCP calls and more examples](clipflow/setup/INDEX.md)

</details>

<details>
<summary><strong>Skills</strong></summary>

ClipFlow adds six Markdown guides to each video project. Files you have edited stay as they are. Set `CLIPFLOW_SKILLS=0` to skip them.

[Editing](.agents/skills/clipflow-editing/SKILL.md) · [Picture](.agents/skills/clipflow-picture/SKILL.md) · [Sound design](.agents/skills/clipflow-sound-design/SKILL.md) · [Motion design](.agents/skills/clipflow-motion-design/SKILL.md) · [Styles](.agents/skills/clipflow-styles/SKILL.md) · [Performance](.agents/skills/clipflow-performance/SKILL.md)

**Agent Memory** carries preferences you approve across projects. Edit the rules or turn it off in Live settings.

</details>

### Development

Start with the [package map](clipflow/README.md). The [packaging guide](packaging/README.md) covers installers.

```sh
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync python -m pytest -q --capture=sys
```

This checkout also has optional end-of-turn reminders for [Codex](.codex/hooks.json), [Claude Code](.claude/settings.json) and [Antigravity](.agents/hooks.json).

[MIT license](LICENSE)
