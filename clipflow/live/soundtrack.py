"""Read what the seek rail shows of a version's sound: its loudness and where each sound was placed."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from clipflow.live.version_changes import read_plan

STEP = 0.01  # Seconds of sound per loudness value.
_LONGEST = 1200  # Seconds of sound worth drawing.
_BED = ("music", "scene")  # These play under most of the edit, so marks for them would say nothing.
_SAME = 0.0008  # Mean loudness difference: the same mix measured under 0.0006 after encoding, other mixes mostly far more.
_EDGE = 10  # Values at both ends that an encoder may change.
_NEAREST = 60  # Newest mixes before the version to look through.


def decoded(sound: Path) -> Iterator[tuple[np.ndarray, int]]:
    """Yield the first audio stream as (channels, samples) blocks with the sample rate, up to 20 minutes."""
    import av

    total = 0
    with av.open(str(sound)) as media:
        if not media.streams.audio:
            return
        stream = media.streams.audio[0]
        rate = stream.rate or 44100
        for frame in media.decode(stream):
            data = frame.to_ndarray().astype(np.float32)
            if frame.format.is_packed:
                data = data.reshape(-1, len(frame.layout.channels)).T
            yield data, rate
            total += data.shape[-1]
            if total > rate * _LONGEST:
                return


@lru_cache(maxsize=128)
def _measured(path: str, size: int, changed: int) -> np.ndarray:
    blocks, rate = [], 44100
    for data, rate in decoded(Path(path)):  # noqa: B007
        blocks.append(np.square(data).mean(axis=0))
    if not blocks:
        return np.zeros(0, np.float32)
    power = np.concatenate(blocks)
    edges = np.arange(0, power.size, STEP * rate).astype(int)
    level = np.sqrt(np.add.reduceat(power, edges) / np.diff(np.append(edges, power.size)))
    return (level / (float(level.max()) or 1.0)).astype(np.float32)


def loudness(sound: Path) -> np.ndarray:
    """Measure RMS every `STEP` seconds as a share of the loudest moment; empty without sound.

    Peaks of a mastered song are all alike, so beats show only in RMS.
    """
    try:
        info = sound.stat()
        return _measured(str(sound), info.st_size, info.st_mtime_ns)
    except (OSError, ValueError):
        return np.zeros(0, np.float32)


def _mix_of(snapshot: Path) -> Optional[Path]:
    """Find the saved mix a version without a plan plays: the one with the same loudness all the way through."""
    levels, made = loudness(snapshot), snapshot.stat().st_mtime
    runs = [(path.stat().st_mtime, path) for path in (snapshot.parent.parent / "mcp").glob("audio-*/master.wav")]
    best, difference, tried = None, _SAME, 0
    for _, path in sorted((run for run in runs if run[0] <= made + 5), reverse=True)[:_NEAREST]:
        settings = path.with_name("audio.json")
        if not settings.is_file() or abs(json.loads(settings.read_text(encoding="utf8"))["duration"] - len(levels) * STEP) > 0.15:
            continue
        other, tried = loudness(path), tried + 1
        size = min(len(levels), len(other))
        for shift in range(-6, 7):  # Encoding a video can move its sound by a few hundredths.
            a, b = levels[max(0, shift):size + min(0, shift)], other[max(0, -shift):size - max(0, shift)]
            a, b = a[_EDGE:-_EDGE], b[_EDGE:-_EDGE]
            if len(a) and (now := float(np.abs(a - b).mean())) < difference:
                best, difference = path, now
        if tried == 15:
            break
    return best


def placed_sounds(snapshot: Path) -> list[dict]:
    """List the sounds and lines of a version's mix by start: `name`, `start` and `end` in its seconds.

    Empty when ClipFlow did not mix the version's sound or the mix is gone. Music and source sound are left out.
    """
    try:
        edit = (read_plan(snapshot) or {}).get("edit") or {}
        mix = snapshot.parent.parent.parent / edit["music_path"] if edit.get("music_path") else _mix_of(snapshot)
        if mix is None:
            return []
        data = json.loads(mix.with_name("audio.json").read_text(encoding="utf8"))
        skipped, sounds = edit.get("music_start") or 0.0, []
        for track in data["tracks"]:
            if track["muted"] or track["role"] in _BED:
                continue
            for event in track["events"]:
                tempo = event["tempo"] if isinstance(event["tempo"], (int, float)) else 1.0
                start = event["at"] - skipped
                # `at` of another anchor is the hit itself, and where the sound ends is known only to the mixer.
                length = event["duration"] / event["rate"] / tempo if event["anchor"] == "start" else 0.0
                if start + length >= 0:
                    sounds.append(dict(name=track["name"], start=max(0.0, start), end=start + length))
        return sorted(sounds, key=lambda s: s["start"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
