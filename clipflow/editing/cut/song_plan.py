"""Look at the song and check an agent's plan of chapters and moments against it."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from clipflow.core.files import write_json_atomic
from clipflow.editing.cut.cut_notes import looked_shot, moment_findings, normalize_moment, story_notes
from clipflow.editing.cut.sequence_timing import cut_min_hold
from clipflow.editing.dialogue.dialogue_timing import spoken_spans
from clipflow.editing.review.source_look import (
    MUTED_NOTE,
    MUTED_SHARE,
    muted_share,
    muted_spans,
    muted_text,
    shots_in_range,
    transcript_snapshot,
)

CHAPTER_SECONDS = (15.0, 30.0)
ENERGY_WINDOW_SECONDS = 5.0
BEAT_SNAP_SECONDS = 0.5


def chapter_count(song_seconds: float) -> int:
    """Return how many 15-30 s chapters cover a song; under 30 s it is one chapter."""
    return max(1, math.ceil(song_seconds / CHAPTER_SECONDS[1] - 1e-9))


def energy_profile(activity, song_seconds: float) -> List[Dict[str, Any]]:
    """Return 5 s energy levels and whether the tracked pulse covers each window.

    Levels are min-max normalized, overlap-weighted mean `energy_db`; an empty list means no usable energy.
    """
    if any(r in activity.reason for r in ("silent", "empty_features", "nonfinite_features")):
        return []
    has_pulse = "insufficient_beats" not in activity.reason.split(",")
    windows: List[Tuple[float, float, Any]] = []
    start = 0.0
    while start < song_seconds - 1e-9:
        end = min(start + ENERGY_WINDOW_SECONDS, song_seconds)
        weight = total = 0.0
        for sample in activity.samples:
            overlap = min(sample.end, end) - max(sample.start, start)
            if overlap > 0:
                weight += overlap
                total += overlap * sample.energy_db
        windows.append((start, end, total / weight if weight else None))
        start = end
    values = [v for _, _, v in windows if v is not None]
    if not values:
        return []
    low, high = min(values), max(values)
    return [
        dict(
            start=round(a, 2), end=round(b, 2),
            level=0 if v is None or high <= low else int(round(9 * (v - low) / (high - low))),
            beats=has_pulse and not any(x < b and y > a for x, y in activity.unreliable_ranges),
        )
        for a, b, v in windows
    ]


def _snap(time: float, beats: Sequence[float]) -> float:
    nearest = min(beats, key=lambda b: abs(b - time), default=None)
    return nearest if nearest is not None and abs(nearest - time) <= BEAT_SNAP_SECONDS else time


PathLike = Union[Path, str]


LOOK_SONG_ZOOM_SECONDS = 30.0  # a zoom lists every beat; a longer range reads as noise
STRONG_HIT = 7  # off-beat hits at least this strong (0-9) are listed
ON_BEAT_SECONDS = 0.05  # an onset this close to a beat is that beat


def song_hits(music, start: float, end: float) -> Dict[str, Any]:
    """List beats and strong off-beat hits of a song range with a 0-9 strength ranked within the song.

    Raw accents sit in a narrow band (0.11-0.29 on the test song), so a rank reads better than the number.

    Args:
        music: The song's `MusicAnalysis`; times are song seconds, as `music_start`.

    Returns:
        `range`, `bpm`, `beats` and `hits` as `{time, strength}` in time order.
    """
    from bisect import bisect_left

    accent: Dict[float, float] = {}
    for event in [*music.beats, *music.onsets]:
        accent[event.time] = max(accent.get(event.time, 0.0), event.accent_score)
    ranked = sorted(accent.values())
    beat_times = sorted({b.time for b in music.beats})

    def strength(time):
        return min(9, bisect_left(ranked, accent[time]) * 10 // len(ranked))

    def on_beat(time):
        k = bisect_left(beat_times, time)
        return any(abs(beat_times[j] - time) <= ON_BEAT_SECONDS for j in (k - 1, k) if 0 <= j < len(beat_times))

    beats = [dict(time=round(t, 2), strength=strength(t)) for t in beat_times if start <= t < end]
    hits = [dict(time=round(t, 2), strength=strength(t)) for t in sorted({o.time for o in music.onsets})
            if start <= t < end and not on_beat(t) and strength(t) >= STRONG_HIT]
    return dict(range=[start, end], bpm=round(music.bpm, 1), beats=beats, hits=hits)


def _activity_data(activity, audio_sha256: str) -> dict:
    """Preserve full measurement bounds and flag unavailable bass before caching."""
    bass = "bass_unavailable" not in activity.reason.split(",")
    return dict(audio_sha256=audio_sha256, reason=activity.reason, gaps=activity.unreliable_ranges,
                tempo_checked=True,
                samples=[[s.start, s.end, s.energy_db, s.bass_db if bass else None, s.onset_count]
                         for s in activity.samples])


def activity_window(data: dict, start: float, end: float) -> dict:
    """Return whole original-grid intervals overlapping the requested song range.

    Returns:
        Energy changes relative to the preceding interval, even outside the range.
    """
    rows = []
    previous: Optional[float] = None
    for a, b, energy, bass, count in data["samples"]:
        if a >= end:
            break
        if b > start:
            delta = None if previous is None else round(energy - previous, 2)
            rows.append([round(a, 5), round(b, 5), round(energy, 2), delta,
                         None if bass is None else round(bass, 2), count, round(count / (b - a), 2)])
        previous = energy
    return dict(track_reason=data["reason"],
                beat_gaps=[[a, b] for a, b in data["gaps"] if a < end and b > start],
                columns=["start", "end", "energy_db", "delta_db", "bass_db", "onset_count", "onsets_per_s"],
                intervals=rows)


def _song_activity(audio: PathLike, directory: Path, start: float, end: float, bpm: float) -> dict:
    """Reuse measured activity or fill a missing or outdated cache on the first range request."""
    from clipflow.core.contracts.sound.music import FALLBACK_BPM
    from clipflow.source.catalog.catalog_cache import fingerprint_source

    path = directory / "activity-v1.json"
    digest = fingerprint_source(audio)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Legacy activity cannot distinguish a measured tempo equal to the fallback.
        if data["audio_sha256"] == digest and (bpm != FALLBACK_BPM or data.get("tempo_checked")):
            return activity_window(data, start, end)
    except (FileNotFoundError, ValueError, TypeError, KeyError, ZeroDivisionError):
        pass
    from clipflow.source.music.song_analysis import analyze_music_with_activity

    data = _activity_data(analyze_music_with_activity(str(audio), target_window=15).activity, digest)
    write_json_atomic(path, data)
    return activity_window(data, start, end)


def song_events(music, start: float, end: float) -> Dict[str, Any]:
    """Select all events in the half-open song interval before rounding for display."""

    def rows(points):
        return [[round(p.time, 5), round(p.strength, 3), round(p.accent_score, 3)]
                for p in points if start <= p.time < end]

    return dict(range=[start, end], bpm=round(music.bpm, 3),
                columns=["time", "onset_strength", "accent_score"],
                beats=rows(music.beats), onsets=rows(music.onsets))


def look_song(audio: PathLike, directory: PathLike, start: Optional[float] = None,
              end: Optional[float] = None) -> Dict[str, Any]:
    """Describe a song for planning chapters: length, tempo, 5 s energy levels and beat-snapped chapter edges.

    The first call writes `music.json` and `song.json` into `directory`; later calls and try_cut reuse them.
    With both bounds it returns beat and onset rows plus overlapping activity intervals in song seconds.

    Returns:
        For a whole song, `duration`, `bpm`, `energy` (`level` 0-9 per window), `chapters`
        (`music_start` and `duration` that meet end to end) and the `music` path.

    Raises:
        ValueError: Only one of start and end, or a zoom range over 30 s or outside the song.
    """
    from clipflow.editing.cut.free_cut import MUSIC_FORMAT, load_music
    from clipflow.source.catalog.catalog_cache import fingerprint_source

    directory = Path(directory)
    if (start is None) != (end is None):
        raise ValueError("give both start and end to zoom in, or neither for the whole song")
    summary = directory / "song.json"
    cached = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else None
    if start is not None and end is not None:
        whole = cached if cached is not None else look_song(audio, directory)
        start, end = float(start), float(end)
        if not 0 <= start < end <= whole["duration"] + 0.05 or end - start > LOOK_SONG_ZOOM_SECONDS:
            raise ValueError(f"start and end must be an increasing range of at most {LOOK_SONG_ZOOM_SECONDS:g} s "
                             f"inside the {whole['duration']:g} s song")
        music = load_music(whole["music"], audio)
        return dict(song_events(music, start, end), activity=_song_activity(audio, directory, start, end, music.bpm))
    music_path = directory / "music.json"
    if cached is not None:
        # Older summaries treated an empty gap list as evidence of a pulse, even with 0–1 beats.
        if any(row.get("beats") for row in cached.get("energy", [])):
            try:
                beats = json.loads(music_path.read_text(encoding="utf-8"))["music"]["beats"]
            except (OSError, ValueError, KeyError, TypeError):
                # A summary can still be inspected. Range requests validate the full analysis.
                return cached
            if isinstance(beats, list) and len(beats) < 2:
                for row in cached["energy"]:
                    row["beats"] = False
        return cached
    directory.mkdir(parents=True, exist_ok=True)
    from clipflow.source.music.song_analysis import analyze_music_with_activity

    analysis = analyze_music_with_activity(str(audio), target_window=15)
    music = analysis.music
    digest = fingerprint_source(audio)
    write_json_atomic(music_path, dict(format=MUSIC_FORMAT, kind="music", audio_sha256=digest,
                                       music=music.model_dump(mode="json")))
    write_json_atomic(directory / "activity-v1.json", _activity_data(analysis.activity, digest))
    count = chapter_count(music.duration)
    beats = [b.time for b in music.beats]
    song_end = math.floor(music.duration * 1000) / 1000
    edges = [0.0] + [round(_snap(music.duration * i / count, beats), 3) for i in range(1, count)] + [song_end]
    result = dict(
        duration=round(music.duration, 2), bpm=round(music.bpm, 1),
        energy=energy_profile(analysis.activity, music.duration),
        chapters=[dict(music_start=a, duration=round(b - a, 3)) for a, b in zip(edges, edges[1:])],
        music=str(music_path),
    )
    write_json_atomic(summary, result)
    return result


def plan_problems(chapters: List[dict], song_end: float, snapshot: dict, why: str = "") -> List[str]:
    """Check a plan's frame: chapters meet end to end and their source holds enough footage.

    Args:
        chapters: `{music_start, duration, source: [start, end], flashback?}` in song order.
        song_end: Last song second, as look_song's chapters give it.
        why: Why the plan covers only part of the song; required for such a window.
    """
    problems = []
    start = edge = chapters[0]["music_start"] if chapters else 0.0
    for k, ch in enumerate(chapters):
        a, b = ch["source"]
        if abs(ch["music_start"] - edge) > 0.05:
            problems.append(f"chapter {k} starts at {ch['music_start']:.2f} s; the previous one ends at {edge:.2f} s")
        edge = ch["music_start"] + ch["duration"]
        if any("speed" in moment for moment in ch.get("moments", [])):
            # Only moment_findings can measure the playback length of a retimed selection.
            continue
        footage = sum(min(s["candidate"]["source_end"], b) - max(s["candidate"]["source_start"], a)
                      for s in shots_in_range(snapshot, a, b))
        if footage < ch["duration"]:
            problems.append(f"chapter {k}: source {a:.0f}-{b:.0f} holds {footage:.1f} s of footage for "
                            f"{ch['duration']:.1f} s of music; widen it")
    if edge > song_end + 0.05:
        problems.append(f"chapters end at {edge:.2f} s; the song lasts {song_end:.2f} s")
    elif (start > 0.05 or song_end - edge > 0.05) and not why.strip():
        problems.append(f"the plan covers {start:.2f}-{edge:.2f} s of the {song_end:.2f} s song; "
                        "say in why why this window, or plan the whole song")
    return problems


def plan_notes(chapters: List[dict]) -> List[str]:
    """Name chapters that start before the previous one in the source and are not marked flashback."""
    return [f"chapter {k} starts before chapter {k - 1} in the source; make sure it does not undo what the viewer "
            "already saw, or mark flashback: true if the brief wants one"
            for k, ch in enumerate(chapters)
            if k and ch["source"][0] < chapters[k - 1]["source"][0] and not ch.get("flashback")]


def off_plan(clips: List[dict], source: Sequence[float]) -> List[str]:
    """Name clips outside their chapter's planned source range."""
    a, b = source
    return [f"clip {i} (source {c['source_start']:.1f}) is outside this chapter's planned range {a:.0f}-{b:.0f}; "
            "follow the plan or change it with plan_song"
            for i, c in enumerate(clips) if c["source_start"] < a - 0.05 or c["source_end"] > b + 0.05]


def plan_song(video: PathLike, chapters: List[dict], *, catalog: PathLike, song: Dict[str, Any], brief: str,
              why: str = "", looked: Optional[dict] = None, saved: Optional[List[dict]] = None,
              hits: Optional[List[List[dict]]] = None) -> Dict[str, Any]:
    """Check the agent's plan, built from moments it saw, against the song's chapters and the source's footage.

    Needs written before looking became "close-up, face" over a back and a white flash;
    a plan is now made of shots the agent looked at, with what it saw in them.

    Args:
        song: look_song's result for the song.
        brief: What the whole edit is about.
        why: Why the plan covers only part of the song.
        looked: `{"shots": [id prefixes], "ranges": [[start, end]]}` the agent opened with look_shot;
            `None` skips that check.
        saved: The chapters of the plan saved before; a chapter given `add` appends to its moments.
        hits: Strong beats and hits (`{time, strength}`) of each chapter's window, in chapter order.

    Returns:
        `status` ("ok", "draft" while moments are missing, or "problems"), `problems`, `todo`, `notes`
        (hints; they do not block), `brief`, `why` and the normalized `chapters`, whose `needs` are
        their moments' roles; the last one has `final` true.
    """
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog

    with SourceCatalog(Path(catalog)) as database:
        snapshot = database.get_analysis(fingerprint_source(video), include_motion=False)
    if snapshot is None:
        raise ValueError(f"{Path(video).name} has no analysed shots; call prepare_source first")
    planned: List[Dict[str, Any]] = []
    problems: List[str] = []
    todo: List[str] = []
    notes: List[str] = []
    for k, c in enumerate(chapters):
        before = next((s for s in saved or [] if abs(s["music_start"] - float(c["music_start"])) <= 0.05), {})
        raw = c["moments"] if "moments" in c else before.get("moments", [])
        minimum = c.get("min_hold", before.get("min_hold") if "moments" not in c else None)
        moments = [normalize_moment(m) for m in [*raw, *(c.get("add") or [])] if isinstance(m, dict)]
        if c.get("needs") and not moments:
            problems.append(f"chapter {k}: needs written before looking are not taken; look_shot shots and give "
                            'each as a moment: {"shot", "saw", "role"}')
        planned.append(dict(music_start=float(c["music_start"]), duration=float(c["duration"]),
                            source=[float(c["source"][0]), float(c["source"][1])],
                            story=str(c.get("story") or before.get("story") or "").strip(), moments=moments,
                            needs=[m["role"] for m in moments], flashback=bool(c.get("flashback", False)),
                            **({"min_hold": cut_min_hold(minimum)} if minimum is not None else {}),
                            **({"jump": str(c["jump"]).strip()} if str(c.get("jump") or "").strip() else {})))
    if planned:
        planned[-1]["final"] = True  # its last moment is how the edit ends
    last = song["chapters"][-1]
    problems += plan_problems(planned, last["music_start"] + last["duration"], snapshot, why)
    with SourceCatalog(Path(catalog)) as database:
        _, analysis = transcript_snapshot(database, fingerprint_source(video))
        speech = spoken_spans(analysis)
    muted = muted_spans(video)
    for k, chapter in enumerate(planned):
        for j, m in enumerate(chapter["moments"]):
            shot = looked_shot(snapshot, m)
            if shot is not None:
                a, b = m.get("trim") or (shot["candidate"]["source_start"], shot["candidate"]["source_end"])
                if muted_share(a, b, muted) >= MUTED_SHARE:
                    notes.append(f"chapter {k} moment {j}: shot {m['shot']} overlaps a part with "
                                 f"no sound ({muted_text(a, b, muted)}); {MUTED_NOTE}")
        found, wanted, hints = moment_findings(k, chapter, snapshot, looked, (hits or [])[k] if hits and k < len(hits)
                                               else [])
        problems += found
        todo += wanted
        notes += hints + story_notes(k, chapter, snapshot, speech)
    status = "problems" if problems else "draft" if todo else "ok"
    return dict(status=status, problems=problems, todo=todo, notes=plan_notes(planned) + notes,
                brief=brief.strip(), why=why.strip(), chapters=planned)
