"""Inspect local music activity without editing videos or calling models."""

import argparse
from dataclasses import asdict, replace
from html import escape
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

# Allow the documented direct script invocation from an uninstalled checkout.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.music import analyze_music_with_activity
from clipflow.music.models import PreparedMusic




def select_diagnostic_window(music, *, start, duration):
    """Select an explicit valid interval in source-music seconds without mutation."""
    if (not math.isfinite(start) or not math.isfinite(duration) or start < 0
            or duration <= 0 or start + duration > music.duration):
        raise ValueError("Explicit music window must fit inside the real audio duration")
    return music.model_copy(update={"best_start": start, "best_end": start + duration})


def _activity_svg(prepared):
    """Draw source-aligned features and activity intervals using one time axis."""
    music, activity = prepared.music, prepared.activity
    left, width = 80, 880
    x = lambda time: left + width * (time - music.best_start) / music.best_duration
    items = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 580" role="img">',
             '<title>Музичні вимірювання: енергія, атаки та біти</title>',
             '<defs><pattern id="uncertain" width="8" height="8" patternUnits="userSpaceOnUse">'
             '<rect width="8" height="8" fill="#e8e8ed"/><path d="M0 8 L8 0" stroke="#a0a0ab"/></pattern></defs>',
             '<rect width="1000" height="580" fill="#ffffff"/>',
             '<g font-family="sans-serif" font-size="16" fill="#25252b">',
             '<text x="80" y="28">Діагностика музики — переходи та відео ще не генеруються</text>']
    panels = [(75, 135, "Енергія RMS, dBFS", -65, 0,
               [sample.energy_db for sample in activity.samples], "#577b9e"),
              (265, 120, "Сила атак (onset)", 0, max([1., *[sample.onset_strength for sample in activity.samples]]),
               [sample.onset_strength for sample in activity.samples], "#59843b")]
    for top, height, label, minimum, maximum, values, color in panels:
        items.append(f'<text x="80" y="{top - 15}">{label}</text>')
        for value in (minimum, (minimum + maximum) / 2, maximum):
            y = top + height * (maximum - value) / (maximum - minimum)
            items.append(f'<path d="M80 {y} H960" stroke="#dedee3"/><text x="15" y="{y + 5}">{value:g}</text>')
        points = []
        for sample, value in zip(activity.samples, values):
            if sample.end <= music.best_start or sample.start >= music.best_end:
                continue
            y = top + height * (maximum - np.clip(value, minimum, maximum)) / (maximum - minimum)
            points.extend([(x(max(sample.start, music.best_start)), y), (x(min(sample.end, music.best_end)), y)])
        path = " ".join(f'{"M" if i == 0 else "L"}{px:.2f},{py:.2f}' for i, (px, py) in enumerate(points))
        items.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
    items.append('<text x="80" y="465">Знайдені біти (без рекомендацій темпу монтажу)</text>')
    for beat in music.beats:
        if music.best_start <= beat.time <= music.best_end:
            items.append(f'<path d="M{x(beat.time):.2f} 495 v8" stroke="#727482"/>')
    for time in np.linspace(music.best_start, music.best_end, 6):
        items.append(f'<text x="{x(time):.2f}" y="530" text-anchor="middle">{time - music.best_start:.1f}</text>')
    items.append('<text x="80" y="560">Час від початку уривка, с · риски над шкалою — знайдені біти</text>')
    items.append('</g></svg>')
    return "".join(items)


def _write_click_audio(music, output, ffmpeg):
    """Mark measured beats, not edit cuts, on the unchanged music window."""
    rate = 44100
    target = output / "activity-changes.mp3"
    if target.resolve() == Path(music.file_path).resolve():
        raise ValueError("Diagnostic audio must not overwrite its source")
    decoded = subprocess.run([ffmpeg, "-v", "error", "-ss", str(music.best_start),
        "-t", str(music.best_duration), "-i", music.file_path, "-ac", "2", "-ar", str(rate),
        "-f", "f32le", "pipe:1"], capture_output=True, check=True)
    samples = np.frombuffer(decoded.stdout, dtype="<f4").reshape(-1, 2).copy() * .75
    times = np.arange(round(.025 * rate)) / rate
    click = .25 * np.sin(2 * np.pi * 1800 * times) * np.exp(-180 * times)
    for beat in music.beats:
        if not music.best_start <= beat.time < music.best_end:
            continue
        index = round((beat.time - music.best_start) * rate)
        length = min(len(click), len(samples) - index)
        if length > 0:
            samples[index:index + length] += click[:length, None]
    gain = min(1, .94 / max(float(np.max(np.abs(samples))), 1e-9))
    with tempfile.NamedTemporaryFile(suffix=".mp3", dir=output, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", "2",
            "-i", "pipe:0", "-c:a", "libmp3lame", "-q:a", "2", str(staging)],
            input=(samples * gain).astype("<f4").tobytes(), capture_output=True, check=True)
        subprocess.run([ffmpeg, "-v", "error", "-i", str(staging), "-f", "null", "-"],
                       capture_output=True, check=True)
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return {"status": "ready", "file": target.name, "gain": gain,
            "markers": "measured beat timestamps; not edit cuts"}


def write_diagnostic(prepared: PreparedMusic, output: Path, *, audio=True):
    """Write an inspectable local report and optional audio without model calls."""
    filenames = ("activity.json", "activity.svg", "index.html", "activity-changes.mp3")
    if any((output / name).resolve() == Path(prepared.music.file_path).resolve() for name in filenames):
        raise ValueError("Diagnostic output would overwrite its music source")
    output.mkdir(parents=True, exist_ok=True)
    music, activity = prepared.music, prepared.activity
    evidence = asdict(activity)
    evidence["samples"] = list(evidence["samples"])
    evidence["unreliable_ranges"] = [list(bounds) for bounds in evidence["unreliable_ranges"]]
    report = {
        "provenance": "offline activity diagnostic; no edit plan or model requests",
        "music_source": music.file_path, "estimated_bpm": music.bpm,
        "music_window": {"source_start": music.best_start, "source_end": music.best_end,
                         "duration": music.best_duration},
        "activity": evidence,
        "beats_source_seconds": [beat.time for beat in music.beats],
        "audio": {"status": "disabled" if not audio else "pending"},
    }
    # Retain analysis even if optional media output fails.
    write_json_atomic(output / "activity.json", report, ensure_ascii=False)
    (output / "activity.svg").write_text(_activity_svg(prepared), encoding="utf-8")
    if audio:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            report["audio"] = {"status": "skipped", "reason": "ffmpeg_unavailable"}
        else:
            try:
                report["audio"] = _write_click_audio(music, output, ffmpeg)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                report["audio"] = {"status": "failed", "reason": str(error)}
    write_json_atomic(output / "activity.json", report, ensure_ascii=False)
    rows = "".join(f'<tr><td>{max(sample.start, music.best_start) - music.best_start:.2f}–'
                   f'{min(sample.end, music.best_end) - music.best_start:.2f}</td>'
                   f'<td>{sample.energy_db:.2f}</td><td>{sample.onset_strength:.3f}</td></tr>'
                   for sample in activity.samples if sample.end > music.best_start and sample.start < music.best_end)
    player = ('<audio controls src="activity-changes.mp3"></audio>' if report["audio"]["status"] == "ready" else "")
    html = ('<!doctype html><html lang="uk"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>Музичні вимірювання</title><style>body{font:16px/1.5 system-ui;max-width:1050px;'
            'margin:24px auto;padding:0 16px}img,audio{width:100%}table{border-collapse:collapse;width:100%}'
            'th,td{text-align:left;padding:8px;border-bottom:1px solid #ddd}</style>'
            f'<h1>{escape(Path(music.file_path).name)}</h1><p>Акустичні вимірювання. '
            f'Якість даних: {escape(activity.reason)}.</p>'
            '<img src="activity.svg" alt="Графік виміряної енергії, сили атак і бітів">'
            '<p>Клацання позначають знайдені біти. Це не переходи готового едіту.</p>'
            f'{player}<table><thead><tr><th>Час уривка, с</th><th>Енергія, dBFS</th>'
            f'<th>Сила атак</th></tr></thead><tbody>{rows}</tbody></table></html>')
    (output / "index.html").write_text(html, encoding="utf-8")
    return report


def main():
    """Run an offline diagnostic using the existing beat extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--duration", type=float, default=40)
    parser.add_argument("--start", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")
    prepared = analyze_music_with_activity(str(args.audio.resolve()), target_window=args.duration)
    if args.start is not None:
        prepared = replace(prepared, music=select_diagnostic_window(prepared.music, start=args.start, duration=args.duration))
    result = write_diagnostic(prepared, args.output.resolve(), audio=not args.no_audio)
    print(json.dumps({"output": str(args.output.resolve()), "quality": result["activity"]["reason"],
                      "measured_beats": len(result["beats_source_seconds"]), "audio": result["audio"]}, indent=2))
    return 1 if result["audio"]["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
