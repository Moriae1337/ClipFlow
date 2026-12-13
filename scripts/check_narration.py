"""Run a voice-only Windows essay through a new local ClipFlow stdio process."""

import asyncio
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import correlate

ROOT = Path(__file__).resolve().parents[1]
FPS = 30
RATE = 48000
LINES = [
    "On a blank page, your eye goes straight to the dot.",
    "Add a crowd of dots, and suddenly you have to search for it.",
    "Take the crowd away. The empty space was doing half the work.",
]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def card(folder, index, frames):
    """Prepare three original silent print layouts with a common focal point."""
    width, height = 720, 1280
    ink, red, paper = "#192d37", "#d64426", "#faf2df"
    page = Image.new("RGB", (width * 2, height * 2), paper)
    draw = ImageDraw.Draw(page)

    def label(x, y, text, font, size, color=ink, anchor="ls"):
        face = ImageFont.truetype(f"C:/Windows/Fonts/{font}.ttf", size * 2)
        draw.text((2 * x, 2 * y), text, fill=color, font=face, anchor=anchor)

    def line(x, y, u, v, color=ink, weight=1):
        draw.line((2 * x, 2 * y, 2 * u, 2 * v), fill=color, width=weight * 2)

    label(60, 103, "STUDIES IN SEEING", "consolab", 23)
    label(660, 103, f"0{index + 1} / 03", "consola", 23, red, "rs")
    line(60, 128, 660, 128, weight=2)
    for x, dx in ((60, 1), (660, -1)):
        for y, dy in ((206, 1), (820, -1)):
            line(x, y, x + dx * 17, y)
            line(x, y, x, y + dy * 17)
    rng = np.random.default_rng(221)
    for row in range(-5, 6):
        for col in range(-5, 6):
            if (row or col) and index != 1:
                continue
            dx, dy = rng.integers(-7, 8, size=2) if row or col else (0, 0)
            x, y = 360 + col * 52 + dx, 513 + row * 52 + dy
            draw.ellipse(((x - 17) * 2, (y - 17) * 2, (x + 17) * 2, (y + 17) * 2), fill=red)
    if index == 2:
        for x in (90, 405):
            line(x, 513, x + 225, 513, red)
            for at in (x, x + 225):
                line(at, 506, at, 520, red)
    label(60, 947, ["One dot.", "A crowd.", "Empty space."][index], "georgia", 88)
    label(
        62,
        1016,
        ["Where did you look?", "Can you find it again?", "What held your gaze?"][index],
        "georgiai",
        36,
        red,
    )
    line(60, 1135, 660, 1135)
    for i in range(3):
        line(60 + 202 * i, 1135, 256 + 202 * i, 1135, red if i == index else ink, 6 if i == index else 1)
    page = page.resize((width, height), Image.Resampling.LANCZOS)
    noise = rng.normal(0, 2.2, (height, width, 1))
    page = Image.fromarray(np.clip(np.asarray(page) + noise, 0, 255).astype("uint8"))
    stem = folder / f"card-{index + 1}"
    page.save(stem.with_suffix(".png"))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(FPS),
            "-i",
            str(stem.with_suffix(".png")),
            "-frames:v",
            str(frames + 2),
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            str(stem.with_suffix(".mp4")),
        ],
        check=True,
    )
    return stem.with_suffix(".mp4").name


def check_audio(folder, take, mix, render):
    """Compare decoded AAC with each full placed phrase of the master."""
    qa = render["qa"]
    wav, rate = sf.read(folder / "voice.wav", always_2d=True)
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(folder / "essay.mp4"),
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ]
    )
    aac = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    assert rate == RATE and len(wav) == mix["samples"] == qa["expected"] * RATE // FPS
    assert qa["clock_ok"] and len(aac) >= len(wav) - RATE // FPS
    assert mix["peak_dbtp"] < 0 and qa["audio"]["peak_dbtp"] < 0 and not mix["premaster_over_fs"]
    metrics = []
    assert len(mix["events"]) == len(take["phrases"])
    for phrase, event in zip(take["phrases"], mix["events"]):
        a, b = event["first_sample"], event["end_exclusive"]
        assert not event["trimmed"] and not event["source_short"]
        assert a == round(phrase["start"] * rate) and b - a == phrase["samples"] and b <= len(aac)
        x, y = wav[a:b, 0], aac[a:b, 0]
        values = correlate(y, x, method="fft") / (np.linalg.norm(x) * np.linalg.norm(y))
        lag = int(values.argmax()) + 1 - len(x)
        metrics.append(dict(lag_samples=lag, correlation=float(values.max()), samples=b - a))
        assert abs(lag) <= RATE / FPS and values.max() > 0.95
    return metrics


async def essay(session, folder):
    async def call(name, **args):
        result = await session.call_tool(name, args)
        if result.isError:
            raise RuntimeError(result.content[0].text)
        return result.structuredContent or json.loads(result.content[0].text)

    await session.initialize()
    names = {tool.name for tool in (await session.list_tools()).tools}
    assert {
        "narration_capabilities",
        "list_elevenlabs_voices",
        "narrate",
        "mix_audio",
        "render_project",
    } <= names
    voices = (await call("narration_capabilities"))["windows"]
    english = [v["name"] for v in voices["voices"] if v["language"].startswith("en")]
    if not english:
        raise RuntimeError("Install an English System.Speech desktop voice.")
    voice = "Microsoft Zira Desktop" if "Microsoft Zira Desktop" in english else english[0]
    print("Using", voice, flush=True)

    async def speak(lines, **options):
        phrases = [dict(text=t, pause=0.55 if i == len(lines) - 1 else 0.16) for i, t in enumerate(lines)]
        return await call(
            "narrate", request=dict(provider="windows", voice=voice, phrases=phrases, start=0.25, **options)
        )

    preview = await speak(["A study in empty space."], preview=True)
    shutil.copyfile(folder / preview["phrases"][0]["path"], folder / "preview.wav")
    imported = await call("narrate", request=dict(provider="wav", phrases=[dict(wav="preview.wav")]))
    assert not imported["phrases"][0]["words"]
    assert imported["phrases"][0]["sha256"] == preview["phrases"][0]["sha256"] or np.array_equal(
        sf.read(folder / imported["phrases"][0]["path"])[0], sf.read(folder / "preview.wav")[0]
    )
    original = await speak([LINES[0], "Now look for the same dot.", LINES[2]])
    take = await speak(LINES)
    baseline = await speak(LINES, reuse=False)
    warm = await speak(LINES)
    variants = dict(original=original, revised=take, uncached=baseline, warm=warm)
    misses = {k: sum(not p["cached"] for p in v["phrases"]) for k, v in variants.items()}
    print("Cache misses", misses, flush=True)
    assert list(misses.values()) == [3, 1, 3, 0]
    for i in (0, 2):
        assert original["phrases"][i]["path"] == take["phrases"][i]["path"]
    lengths = {k: [p["samples"] for p in v["phrases"]] for k, v in variants.items()}
    save(
        folder / "reuse.json",
        dict(misses=misses, lengths=lengths, manifests={k: v["manifest"] for k, v in variants.items()}),
    )
    save(folder / "narration.json", take)
    plan = take["audio"].copy()
    total = math.ceil(plan["duration"] * FPS)
    plan["duration"] = total / FPS
    mix = await call("mix_audio", plan=plan)
    shutil.copyfile(folder / mix["master"], folder / "voice.wav")
    save(folder / "mix.json", mix)

    cues = []

    def cue(index, word):
        p = take["phrases"][index]
        start = next((w["start"] for w in p["words"] if w["text"].lower() == word), None)
        seconds = p["start"] + (start or 0)
        frame = round(seconds * FPS)
        cues.append(
            dict(
                word=word,
                basis="word" if start is not None else "phrase",
                frame=frame,
                rounding_ms=1000 * (frame / FPS - seconds),
            )
        )
        return frame

    edges = [0, cue(1, "crowd"), cue(2, "away"), total]
    clips = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        path = card(folder, i, b - a)
        clips.append(
            dict(
                asset_path=path,
                source_start=0,
                source_end=(b - a) / FPS,
                timeline_start=a / FPS,
                timeline_end=b / FPS,
            )
        )
    project = dict(
        width=720,
        height=1280,
        fps=FPS,
        audio=plan,
        edit=dict(music_path="voice.wav", music_end=total / FPS, clips=clips),
        markers=[dict(frame=round(p["start"] * FPS), label=p["text"]) for p in take["phrases"]],
    )
    save(folder / "project.json", project)
    preflight = await call("render_project", plan="project.json")
    save(folder / "preflight.json", preflight)
    assert preflight["total"] == total
    render = await call("render_project", plan="project.json", render=True)
    shutil.copyfile(folder / render["output"], folder / "essay.mp4")
    assert [s["start"] for s in render["qa"]["intervals"] if s["kind"] == "still"] == edges[:-1]
    metrics = check_audio(folder, take, mix, render)
    report = dict(
        voice=voice,
        misses=misses,
        lengths=lengths,
        phrases=metrics,
        cuts=edges,
        cues=cues,
        master_peak_dbtp=mix["peak_dbtp"],
        qa=render["qa"],
    )
    save(folder / "check.json", report)
    print(json.dumps(report, indent=2))
    assert lengths["revised"] == lengths["uncached"] == lengths["warm"]


async def main():
    folder = ROOT / "output" / "narration-demo" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    params = StdioServerParameters(
        command=sys.executable,
        cwd=str(ROOT),
        args=["-m", "clipflow.interfaces.mcp_server", "--workspace", str(folder)],
    )
    with (folder / "server.log").open("w", encoding="utf-8") as log:
        async with stdio_client(params, errlog=log) as streams, ClientSession(*streams) as session:
            await essay(session, folder)


if __name__ == "__main__":
    asyncio.run(main())
