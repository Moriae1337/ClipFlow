"""Validate observed mouth movement independently of transcript-based suggestions."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Optional, TypeGuard

from clipflow.core.files import source_signature, write_json_atomic

VOICES = ".voices.json"
CHECK = ".check.json"
SEEN = ".seen.json"
CHAPTER = ".chapter.json"
LOOK = ".look.json"

FAILURES = ("silent", "wrong_speaker", "desync")
ASK = (
    "Review the entire moving source interval with sound. Stills and transcripts alone cannot establish speech. "
    "speech: 'none' if no visible speaking, or every visible utterance as [{start,end,line}] "
    "in absolute song seconds with its matching original voice index. "
    "Report silent, wrong_speaker, desync or unknown when appropriate."
)


def cut_artifact(plan: Path, suffix: str) -> Path:
    """Replace only the plan suffix so dotted cut names retain their full identity."""
    return plan.with_name(plan.name.removesuffix(".edit_plan.json") + suffix)


def read(plan: Path, suffix: str) -> dict:
    """Read optional evidence for the exact chapter name."""
    path = cut_artifact(plan, suffix)
    return json.loads(path.read_bytes()) if path.exists() else {}


def save_words(result: dict) -> None:
    """Save the selected plan's word timings and add the path to its report."""
    path = cut_artifact(Path(result["plan"]), ".words.json")
    payload = {k: result[k] for k in ("plan", "transcript_id", "word_time_basis", "voices")}
    write_json_atomic(path, payload, ensure_ascii=False, overwrite=False)
    result["words_path"] = str(path)


def placed_voices(plan: Path) -> list[dict]:
    """Read the placed lines in their original order, or an empty list for a silent cut."""
    path = cut_artifact(plan, VOICES)
    return json.loads(path.read_text(encoding="utf-8"))["voices"] if path.is_file() else []


def cut_chapter(plan: Path) -> Optional[dict]:
    """Return the plan chapter a try_cut plan was cut for (`brief`, `story`, `needs`, `clip_needs`, `saws`).

    `None` for a cut made before plans were required.
    """
    path = cut_artifact(plan, CHAPTER)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def revision(plan: Path, clips: list) -> str:
    """Bind the review to picture, original media and placed voices."""
    digest = hashlib.sha256(plan.read_bytes())
    voices = cut_artifact(plan, VOICES)
    if voices.exists():
        digest.update(voices.read_bytes())
    for path in sorted({c["asset_path"] for c in clips if c.get("asset_path")}):
        if Path(path).is_file():
            digest.update(str(source_signature(Path(path))).encode())
    return digest.hexdigest()


def is_number(value) -> TypeGuard[float]:
    """Tell whether a value is a finite int or float, not a bool."""
    return type(value) is int or (type(value) is float and math.isfinite(value))


def intervals(clips, voices):
    """Report all intersections in song seconds without inferring speaker identity."""
    rows = []
    for i, clip in enumerate(clips):
        for voice in voices:
            a = max(clip["timeline_start"], voice["at"])
            b = min(clip["timeline_end"], voice["at"] + voice["duration"])
            if b <= a:
                continue
            row = dict(clip=i, line=voice["line"], start=a, end=b,
                       voice_source_start=voice["source_start"] + (a - voice["at"]))
            if not clip.get("time_map"):
                picture = clip["source_start"] + (a - clip["timeline_start"]) * clip.get("speed", 1)
                row["source_offset_ms"] = round((picture - row["voice_source_start"]) * 1000, 3)
            rows.append(row)
    return rows


def problem(clip: dict, voices: list, speech) -> Optional[str]:
    """Check every observed utterance against its own audible source interval in song seconds."""
    if speech == "none":
        return None
    if speech in FAILURES:
        return f"visible speech rejected ({speech})"
    if not isinstance(speech, list) or not speech:
        return "needs full-motion speech review"
    for span in speech:
        if not isinstance(span, dict):
            return "give start, end and line for each visible utterance"
        a, b, index = (span.get(key) for key in ("start", "end", "line"))
        if not (is_number(a) and is_number(b) and clip["timeline_start"] <= a < b <= clip["timeline_end"]):
            return "invalid visible speech interval in song seconds"
        voice = next((v for v in voices if type(index) is int and v["line"] == index), None)
        if not voice or not (voice["at"] <= a and b <= voice["at"] + voice["duration"] + 1e-9):
            return "visible speech has no covering voice"
        if clip.get("speed", 1) != 1 or not _unit_interval(clip, a, b):
            return "visible speech needs matching original playback timing"
        drift = (clip["source_start"] - clip["timeline_start"]) - (voice["source_start"] - voice["at"])
        if abs(drift) > .001:
            return f"visible speech source mismatch ({drift * 1000:+.1f} ms)"
    return None


def _unit_interval(clip, start, end):
    """Require the original clock only where the mouth was observed moving."""
    if not clip.get("time_map"):
        return True
    from clipflow.core.contracts.plan import TimelineClip

    keys = TimelineClip.model_validate(clip).time_map.keyframes
    for left, right in zip(keys, keys[1:]):
        if left.at + clip["timeline_start"] >= end or right.at + clip["timeline_start"] <= start:
            continue
        if any(abs(k.source - clip["source_start"] - k.at) > 1e-9 for k in (left, right)):
            return False
        if any(h is not None and h.speed != 1 for h in (left.outgoing, right.incoming)):
            return False
    return True


def observations(plans):
    """Flatten verified observations in the same music order as the joined edit."""
    ordered = sorted(plans, key=lambda p: json.loads(p.read_bytes()).get("music_start", 0))
    return [row["speech"] for path in ordered for row in read(path, SEEN).get("seen", [])]


def check_stems(plan, voices, overlays):
    """Reject absent or digitally silent isolated audio during a visible utterance."""
    import wave

    if len(voices) != len(overlays):
        raise ValueError("Every selected voice needs a prepared overlay")
    by_line = {v["line"]: o for v, o in zip(voices, overlays)}
    for speech in observations([plan]):
        if speech == "none":
            continue
        for interval in speech:
            overlay = by_line[interval["line"]]
            with wave.open(str(overlay.asset_path), "rb") as wav:
                rate = wav.getframerate()
                start, end = (round((overlay.source_start + interval[k] - overlay.timeline_start) * rate)
                              for k in ("start", "end"))
                if not 0 <= start < end <= wav.getnframes():
                    raise ValueError("Visible speech outside the isolated audio")
                wav.setpos(start)
                silence = 128 if wav.getsampwidth() == 1 else 0
                if not any(x != silence for x in wav.readframes(end - start)):
                    raise ValueError("Visible speech has a silent voice stem")


def blockers(plan: Path) -> list[str]:
    """Reject stale, incomplete or conflicting observations before rendering or reuse."""
    clips = json.loads(plan.read_bytes()).get("clips", [])
    if not clips:
        return []
    seen = read(plan, SEEN)
    if seen.get("status") == "rejected":
        return seen["problems"]
    answers = seen.get("seen", [])
    if seen.get("speech_revision") != revision(plan, clips) or len(answers) != len(clips):
        return ["missing or stale visible speech review: call check_cut"]
    voices = read(plan, VOICES).get("voices", [])
    issues = []
    for i, (clip, answer) in enumerate(zip(clips, answers)):
        issue = problem(clip, voices, answer.get("speech")) if answer.get("clip") == i else "wrong review clip"
        if issue:
            issues.append(f"clip {i}: {issue}")
    return issues


def final_problem(data: dict, speech, expected=None) -> Optional[str]:
    """Require a full audiovisual verdict per rendered clip, including offscreen passages."""
    clips = data["clips"]
    if not isinstance(speech, list) or len(speech) != len(clips):
        return "review every rendered clip with sound and submit speech in clip order"
    for i, (clip, verdict) in enumerate(zip(clips, speech)):
        if verdict not in ("none", "synced"):
            return f"clip {i}: rejected visible speech ({verdict})"
        if expected is not None and (i >= len(expected) or expected[i] != verdict):
            return f"clip {i}: visible speech differs from source review"
        if verdict == "synced" and not any(
            v["timeline_start"] < clip["timeline_end"]
            and v["timeline_start"] + v["source_end"] - v["source_start"] > clip["timeline_start"]
            for v in data.get("dialogue_overlays", [])
        ):
            return f"clip {i}: no dialogue in the render plan"
    return None
