"""Fixed-window listening comparisons, independent of final composition timing."""

import html
import subprocess
import wave
from pathlib import Path


def mix_story_audition(music: Path, voice: Path, offset: float, destination: Path) -> None:
    """Mix a whole original voice over the fixed music excerpt with documented fixed gains."""
    with wave.open(str(music)) as a, wave.open(str(voice)) as b:
        duration = a.getnframes() / a.getframerate()
        if offset < 0 or offset + b.getnframes() / b.getframerate() > duration + 2 / 44100:
            raise ValueError("The complete voice cannot fit the music audition")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(music),
            "-i",
            str(voice),
            "-filter_complex",
            f"[0:a]volume=0.20[bg];[1:a]aresample=44100,volume=0.75,adelay={round(offset * 44100)}S:all=1[v];[bg][v]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[out]",
            "-map",
            "[out]",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(destination),
        ],
        check=True,
        capture_output=True,
    )
    with wave.open(str(destination)) as output:
        if abs(output.getnframes() / output.getframerate() - duration) > 2 / 44100:
            raise ValueError("Trial mix duration differs from the fixed music window")


def music_fit_review_html(report: dict) -> str:
    """Show editable input provenance alongside separate and combined audition links."""

    def escape(value: object) -> str:
        return html.escape(str(value), quote=True)

    rows = []
    for row in report["comparison"]:
        a = row["assessment"]
        mix = f'<audio controls src="{escape(row["mix"])}"></audio>' if row.get("mix") else ""
        rows.append(
            f"<section><h2>Proposal {a['proposal_index'] + 1}: {escape(a['verdict'])}</h2>"
            f"<p>{escape(a['relation'])}: {escape(a['reason'])}</p>"
            f"<p>Preferred original-music region: {escape(a['region_start'])}–{escape(a['region_end'])}</p>"
            f'<p>Original voice mix:</p><audio controls src="{escape(row["voice"])}"></audio>'
            f"<p>Trial voice + music:</p>{mix}</section>"
        )
    delivery = "".join(
        f"<li>{escape(cue)} — {escape(value['source'])}: {escape(value['description'])}; "
        f"uncertainty: {escape(value['uncertainty'])}</li>"
        for cue, value in report["delivery"].items()
    )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Dialogue and music</title>'
        "<style>body{max-width:900px;margin:40px auto;padding:20px;font:18px system-ui}section{border-top:1px solid #aaa;padding:20px 0}</style>"
        f"<h1>Dialogue and music comparison</h1><p>Outcome: {escape(report['outcome'])}</p>"
        f"<p>Brief: {escape(report['brief'])}</p><p>Fixed music window: {report['music_start']}–{report['music_end']} seconds.</p>"
        f"<p>Music character ({escape(report['music']['status'])}): {escape(report['music']['character'])}</p>"
        '<audio controls src="music.wav"></audio><p>Trial gains: voice 0.75, music 0.20. '
        "Voice retains its original source mix, which may contain background music/SFX. "
        "No separation, final timing or human acceptance is implied.</p>"
        + "".join(rows)
        + "<h2>Delivery evidence</h2><ul>"
        + delivery
        + '</ul><p><a href="music-fit.json">Full evidence and provenance</a></p></html>'
    )
