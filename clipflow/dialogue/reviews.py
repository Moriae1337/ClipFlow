"""Export source-audio auditions and an escaped, portable moment review."""

import html
import subprocess
import wave
from pathlib import Path
from typing import Any

from clipflow.dialogue.constants import MIN_PHRASE_PAUSE_SECONDS


def export_story_audio(sources: list[Path], destination: Path) -> None:
    """Concatenate complete original auditions with the existing inter-phrase pause."""
    with wave.open(str(sources[0]), "rb") as first, wave.open(str(destination), "wb") as output:
        params = first.getparams()
        output.setparams(params)
        silence = b"\0" * (
            round(params.framerate * MIN_PHRASE_PAUSE_SECONDS) * params.nchannels * params.sampwidth
        )
        for index, source in enumerate(sources):
            with wave.open(str(source), "rb") as audio:
                if (
                    audio.getnchannels(),
                    audio.getsampwidth(),
                    audio.getframerate(),
                    audio.getcomptype(),
                ) != (params.nchannels, params.sampwidth, params.framerate, params.comptype):
                    raise ValueError("Audition formats must match")
                if index:
                    output.writeframes(silence)
                output.writeframes(audio.readframes(audio.getnframes()))


def export_moment_audio(source: Path, start: float, end: float, destination: Path) -> None:
    """Export the original audio on the full-transcription clock, retaining pauses."""
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-af",
            # Whisper indexes decoded PCM samples, including files with discontinuous packet timestamps.
            f"asetpts=N/SR/TB,atrim=start={start}:end={end},asetpts=PTS-STARTPTS",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(destination),
        ],
        check=True,
        capture_output=True,
    )
    with wave.open(str(destination), "rb") as audition:
        expected_frames = (end - start) * audition.getframerate()
        if audition.getnframes() <= 0 or abs(audition.getnframes() - expected_frames) > 2:
            raise ValueError("Audition duration does not match the complete source interval")


def moment_review_html(report: dict[str, Any]) -> str:
    """Render original quotes alongside explicitly unverified model assessments."""

    def escape(value: object) -> str:
        return html.escape(str(value), quote=True)

    rows = []
    by_id = {m["option"]["cue_id"]: m for m in report["moments"]}
    for story in report.get("stories", []):
        proposal = story["proposal"]
        quotes = "".join(
            f"<li><blockquote>{escape(by_id[beat['cue_id']]['option']['text'])}</blockquote>"
            f"<p>{escape(beat['meaning'])} {escape(beat['context_explanation'])}</p></li>"
            for beat in proposal["beats"]
        )
        player = f'<audio controls src="{escape(story["audio"])}"></audio>' if story.get("audio") else ""
        player += f'<p><a href="{escape(story["text"])}">Read only the selected words</a></p>'
        rows.append(
            f"<section><h2>{escape(proposal['audience_takeaway'])}</h2>{player}<ol>{quotes}</ol></section>"
        )
    if "stories" in report:
        rows.append(
            f"<p>Brief: {escape(report['brief'])}</p><p>{escape(report['explanation'])}</p>"
            "<p>Story proposals are model claims. Inter-phrase pause: 0.25 seconds. No music.</p>"
        )
    for moment in report["moments"]:
        option = moment["option"]
        audio = moment.get("audio") if "stories" not in report else None
        player = f'<audio controls src="{escape(audio)}"></audio>' if audio else "<p>Audio not exported.</p>"
        context = " ".join(
            report["transcript"]["segments"][index]["text"] for index in moment["context_segment_indexes"]
        )
        speaker_note = "Speaker and vocal delivery: unknown. Listen before approving."
        if report.get("speaker_attribution") is not None:
            attribution = report["speaker_attribution"]
            assignments = [
                s for s in attribution["segments"] if s["segment_index"] in option["segment_indexes"]
            ]
            ids = {sid for s in assignments for sid in s["speaker_ids"]}
            labels = [
                f"{i['character_name'] or i['speaker_id']} ({i['status']})"
                for i in attribution["identities"]
                if i["speaker_id"] in ids
            ]
            speaker_note = (
                "Speaker evidence: "
                + (", ".join(labels) or "unknown")
                + "; assignments: "
                + ", ".join(s["status"] for s in assignments)
                + ". Vocal delivery remains unverified."
            )
        rows.append(
            f"<article><h2>{escape(option['cue_id'])}</h2>"
            f"<p>{option['source_start']:.3f}–{option['source_end']:.3f} seconds</p>"
            f"<blockquote>{escape(option['text'])}</blockquote>{player}"
            f"<p>Before: {escape(option['context_before'])}</p>"
            f"<p>After: {escape(option['context_after'])}</p>"
            f"<p>Model meaning: {escape(moment['meaning'])}</p>"
            f"<p>Model context claim: {escape(moment['context_status'])}, "
            f"{escape(moment['context_explanation'])}</p>"
            f"<p>Context segment references: {escape(moment['context_segment_indexes'])}</p>"
            f"<p>Referenced context: {escape(context)}</p>"
            f"<p>{escape(speaker_note)}</p></article>"
        )
    transcript = "".join(
        f"<p>[{index}] {segment['start']:.3f}–{segment['end']:.3f}: {escape(segment['text'])}</p>"
        for index, segment in enumerate(report["transcript"]["segments"])
    )
    title = "Dialogue story review" if "stories" in report else "Dialogue moment review"
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
        "<style>body{max-width:900px;margin:40px auto;font:18px system-ui;padding:20px}"
        "article{border-top:1px solid #aaa;padding:20px 0}blockquote{font-size:24px}</style>"
        f"<h1>{title}</h1><p>Original source excerpts. Meaning and context "
        "are model claims, not approval for a composition. Audio retains the original mix.</p>"
        f"<p>Selection provider: {escape(report.get('selection_provider', 'unknown'))}; "
        f"model: {escape(report.get('selection_model', 'unknown'))}.</p>"
        + "".join(rows)
        + "<details><summary>Full source transcript</summary>"
        + transcript
        + f'</details><p><a href="{"stories.json" if "stories" in report else "moments.json"}">Source ranges and word timestamps</a></p></html>'
    )
