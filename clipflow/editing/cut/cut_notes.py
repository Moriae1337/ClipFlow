"""Notes Agent Cut reads after a cut: story, seams, still shots, scenes and overrunning lines."""

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from clipflow.core.contracts.retiming import DEFAULT_PLANNING_FPS
from clipflow.core.contracts.sound.speech import MOSTLY_SPEECH
from clipflow.editing.cut.sequence_timing import cut_min_hold
from clipflow.editing.review.source_look import frame_sheets
from clipflow.source.dialogue.transcript_search import source_speech_fraction

PathLike = Union[Path, str]


PLAN_HIT_STRENGTH = 8  # a beat or hit this strong (0-9) is worth a moment that lands on it
HIT_SECONDS = 0.3  # a moment's hit this close to a song hit lands on it
LISTED_HITS = 6


SAME_FRAMING_SHARE = 0.8  # this share of moments with one framing reads as one shot repeated


def looked_shot(snapshot: dict, moment: dict) -> Optional[dict]:
    """Return the analysed shot whose id starts with the moment's `shot`, if any."""
    prefix = moment["shot"]
    return next((s for s in snapshot.get("shots", []) if prefix and s["shot_id"].startswith(prefix)), None)


def story_notes(k: int, chapter: dict, snapshot: dict, speech: Optional[List[Tuple[float, float]]]) -> List[str]:
    """Flag speech, repeated framing and unexplained changes in source order for editorial review."""
    notes, framings = [], []
    previous_start = None
    for j, m in enumerate(chapter["moments"]):
        found = looked_shot(snapshot, m)
        if found is None:
            continue
        a, b = m.get("trim") or (found["candidate"]["source_start"], found["candidate"]["source_end"])
        if previous_start is not None and a < previous_start and not m.get("jump") and not chapter.get("flashback"):
            notes.append(f"chapter {k} moment {j}: source order goes back from {previous_start:g} to {a:g} s")
        previous_start = a
        framings.append(m["saw"].split(":")[0].split()[0].lower() if m["saw"].split() else "")
        share = source_speech_fraction(a, b, speech) if speech else 0.0
        if share >= MOSTLY_SPEECH and "line" not in m:
            notes.append(f"chapter {k} moment {j}: someone talks in this shot ({share:.0%}) and it has no line; "
                         "give it its line, or check on its frames that no mouth moves")
    top = max(set(framings), key=framings.count) if framings else ""
    if len(framings) >= 4 and top and framings.count(top) >= SAME_FRAMING_SHARE * len(framings):
        notes.append(f"chapter {k}: {framings.count(top)} of {len(framings)} moments are {top}; a wide or an "
                     "action shot would give them room")
    return notes


def normalize_moment(moment: dict) -> dict:
    """Normalize a moment, preserving optional playback speed and source-clock trims."""
    speed = moment.get("speed")
    if speed is not None:
        if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("Moment speed must be finite and positive")
        speed = float(speed)
    line = moment.get("line")
    if type(line) is int:
        line = [line, line]
    elif isinstance(line, (list, tuple)) and len(line) == 2 and all(type(n) is int for n in line):
        line = [line[0], line[1]]
    else:
        line = None
    trim = moment.get("trim")
    return dict(shot=str(moment.get("shot", "")).strip(), saw=str(moment.get("saw", "")).strip(),
                role=str(moment.get("role", "")).strip(),
                **({"line": line} if line else {}),
                **({"speed": speed} if speed is not None else {}),
                **({"hit": float(moment["hit"])} if isinstance(moment.get("hit"), (int, float)) else {}),
                **({"jump": str(moment["jump"]).strip()} if str(moment.get("jump") or "").strip() else {}),
                **({"trim": [float(trim[0]), float(trim[1])]} if isinstance(trim, (list, tuple)) and len(trim) == 2
                   else {}),
                over=[dict(shot=str(o.get("shot", "")).strip(), saw=str(o.get("saw", "")).strip())
                      for o in moment.get("over") or [] if isinstance(o, dict)])


def was_looked(shot: dict, looked: dict) -> bool:
    """Return whether look_shot showed a snapshot shot, by its id or a range holding its middle."""
    c = shot["candidate"]
    middle = (c["source_start"] + c["source_end"]) / 2
    return (any(shot["shot_id"].startswith(p) for p in looked.get("shots", []))
            or any(a <= middle <= b for a, b in looked.get("ranges", [])))


def _moment_text(where: str, m: dict) -> List[str]:
    """Ask for the words a moment lacks: what the agent saw and why the moment is there."""
    problems = []
    if not m["saw"]:
        problems.append(f"{where}: write saw: who is in frame, close/medium/wide, a face or a "
                        "back, in its first and last frame")
    if not m["role"]:
        problems.append(f"{where}: write role: what this moment does in the story")
    return problems


def _moment_compared(where: str, m: dict, looked: Optional[dict], resolve: Callable) -> List[str]:
    """Check the shots a moment was compared with."""
    problems: List[str] = []
    for o in m["over"]:
        other = resolve(o["shot"], where, problems)
        if other is not None and looked is not None and not was_looked(other, looked):
            problems.append(f"{where}: look_shot {o['shot']} first: compare with shots you saw")
        if not o["saw"]:
            problems.append(f"{where}: write saw for {o['shot']}, the shot you compared with")
    return problems


def _missed_hits(k: int, moments: List[dict], hits: List[dict]) -> List[str]:
    landed = [m["hit"] for m in moments if "hit" in m]
    missed = [h for h in hits if h["strength"] >= PLAN_HIT_STRENGTH
              and not any(abs(h["time"] - t) <= HIT_SECONDS for t in landed)]
    if not missed:
        return []
    return [f"chapter {k}: strong hits with no moment: "
            + ", ".join(f"{h['time']:.2f} ({h['strength']})" for h in missed[:LISTED_HITS])
            + "; hit=<time> marks intent only. In try_cut, use cut_times for a cut"
              " or events for a source action"]


def moment_findings(k: int, chapter: dict, snapshot: dict, looked: Optional[dict],
                    hits: List[dict]) -> Tuple[List[str], List[str], List[str]]:
    """Check one chapter's moments: each is a shot the agent looked at, with what it saw and its role.

    Args:
        hits: Song beats and hits `{time, strength}` in the chapter's window.

    Returns:
        Problems (block the plan), todo (keep it a draft) and notes (hints only).
    """
    from clipflow.core.contracts.retiming import available_playback_duration
    from clipflow.editing.cut.free_cut import resolve_shot_ids, trim_range
    from clipflow.editing.cut.sequence_timing import MAX_SHOTS

    minimum = cut_min_hold(chapter.get("min_hold"))
    problems: List[str] = []
    todo: List[str] = []
    notes: List[str] = []
    a, b = chapter["source"]
    moments, footage, used = chapter["moments"], 0.0, set()
    measure_playback = "min_hold" in chapter or any("speed" in moment for moment in moments)

    def resolve(wanted, where, problems):
        try:
            return resolve_shot_ids(snapshot, [wanted])[0]
        except ValueError as error:
            problems.append(f"{where}: {error}")
            return None

    for j, m in enumerate(moments):
        where = f"chapter {k} moment {j}"
        found = resolve(m["shot"], where, problems)
        if found is None:
            continue
        # The one hard rule: a planned shot is one the agent has seen.
        if looked is not None and not was_looked(found, looked):
            problems.append(f"{where}: look_shot {m['shot']} first, then write what you saw in it")
        problems += _moment_text(where, m)
        start, end = found["candidate"]["source_start"], found["candidate"]["source_end"]
        if "trim" in m:
            try:
                start, end = trim_range(found, m["trim"])
            except ValueError as error:
                problems.append(f"{where}: {error}")
                continue
        if end <= a or start >= b:
            problems.append(f"{where}: shot {m['shot']} (source {start:.1f}-{end:.1f}) is outside "
                            f"this chapter's source {a:.0f}-{b:.0f}; widen source or pick another shot")
        if "hit" in m and not chapter["music_start"] <= m["hit"] <= chapter["music_start"] + chapter["duration"]:
            problems.append(f"{where}: hit {m['hit']:.2f} is outside this chapter's music")
        problems += _moment_compared(where, m, looked, resolve)
        if not m["over"]:
            notes.append(f"{where}: compare {m['shot']} with one more shot of the same idea and add it to over")
        if (found["shot_id"], start) not in used:
            used.add((found["shot_id"], start))
            left, right = max(start, a), min(end, b)
            length = (available_playback_duration(left, right, m.get("speed", 1.0))
                      if measure_playback else max(0.0, right - left))
            if (measure_playback or "trim" in m) and right > left and length < minimum:
                problems.append(f"{where}: keep at least {minimum:g} s of playback")
            footage += length
    if len(moments) > MAX_SHOTS:
        problems.append(f"chapter {k}: {len(moments)} moments; keep at most {MAX_SHOTS}")
    if not moments:
        todo.append(f"chapter {k}: look_shot a shot of {a:.0f}-{b:.0f} s and add a moment")
    elif footage < chapter["duration"]:
        todo.append(f"chapter {k}: your moments' shots hold {footage:.1f} s for {chapter['duration']:.1f} s of "
                    f"music; look_shot more of {a:.0f}-{b:.0f} s and add moments")
    elif not chapter["story"]:
        problems.append(f"chapter {k}: write its story from your moments: what happens in this part of the edit")
    return problems, todo, notes + _missed_hits(k, moments, hits)


def seam_problems(clips: List[dict], previous: List[List[dict]]) -> List[str]:
    """Name clips that reuse footage of an earlier chapter.

    Args:
        previous: Clips of each earlier chapter, in chapter order.
    """
    problems = []
    for i, clip in enumerate(clips):
        for k, chapter in enumerate(previous):
            if any(clip["source_end"] > c["source_start"] + 0.05 and clip["source_start"] < c["source_end"] - 0.05
                   for c in chapter):
                problems.append(f"clip {i} repeats footage of chapter {k} (source {clip['source_start']:.1f}-"
                                f"{clip['source_end']:.1f}); pick another shot")
                break
    return problems


def seam_notes(clips: List[dict], previous: List[List[dict]]) -> List[str]:
    """Name a back jump in the source across the join with the previous chapter."""
    if not (clips and previous and previous[-1]):
        return []
    jump = previous[-1][-1]["source_start"] - clips[0]["source_start"]
    return [f"clip 0 goes back {jump:.1f} s from the end of the previous chapter; make sure it does not "
            "contradict what the viewer already saw"] if jump > 0 else []


def source_used(clips: List[dict], previous: List[List[dict]], source_end: float) -> Dict[str, Any]:
    """Return the source span used by earlier chapters and by this cut, and source seconds left after both.

    Args:
        source_end: Last source second of the analysed video.
    """
    def span(group):
        return [round(min(c["source_start"] for c in group), 1),
                round(max(c["source_end"] for c in group), 1)] if group else None

    earlier = [c for chapter in previous for c in chapter]
    last = max(c["source_end"] for c in earlier + clips)
    return dict(earlier=span(earlier), this=span(clips), left_after=round(source_end - last, 1))


def picked_sheets(video: PathLike, shots: List[str], catalog: PathLike) -> List[bytes]:
    """Return sheets of the whole shots the agent named, in its order; empty when an id is unknown."""
    from clipflow.editing.cut.free_cut import resolve_shot_ids
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog

    try:
        with SourceCatalog(Path(catalog)) as database:
            snapshot = database.get_analysis(fingerprint_source(video), include_motion=False)
        picked = resolve_shot_ids(snapshot, shots) if snapshot else []
    except (ValueError, OSError):
        return []
    return frame_sheets([(str(video), s["candidate"]["source_start"], s["candidate"]["source_end"])
                         for s in picked])


def quiet_shift(clip: dict, shot: Tuple[float, float], speech: List[Tuple[float, float]]) -> Optional[dict]:
    """Move a talking clip inside its shot to a quiet piece of the same length, or `None` when there is none."""
    from clipflow.editing.dialogue.dialogue_timing import quiet_spans

    length = clip["source_end"] - clip["source_start"]
    spans = quiet_spans([(shot[0], shot[1] - 1 / DEFAULT_PLANNING_FPS)], speech, length)
    pieces = [(a, b) for a, b in spans if b - a >= length]
    if not pieces:
        return None
    # The quiet piece nearest the original keeps the edit's order and moment.
    a, _ = min(pieces, key=lambda piece: abs(piece[0] - clip["source_start"]))
    return dict(clip, source_start=a, source_end=a + length)


STILL_HOLD_SECONDS = 3.0  # a shot held this long reads as a pause
STILL_MOTION = 0.05  # motion_score of a nearly frozen shot
LOUD_LEVEL = 7  # look_song energy level (0-9) of a loud passage


def still_under_loud(clips: List[dict], motions: List[Optional[float]], energy: List[dict],
                     voices: Sequence[dict] = ()) -> List[str]:
    """Name clips that hold a still shot for long while the music is loud, as notes.

    Args:
        energy: `look_song` windows with `start`/`end` relative to the song and a 0-9 `level`.
        voices: Placed lines; a clip a line plays over is left out, since the music is ducked under it.
    """
    # As a problem it cut a 4 s line's own shot to 2.3 s; a speaker held still is normal.
    problems = []
    for i, (clip, motion) in enumerate(zip(clips, motions)):
        hold = clip["timeline_end"] - clip["timeline_start"]
        if motion is None or hold < STILL_HOLD_SECONDS or motion > STILL_MOTION:
            continue
        if any(voice_overlap(clip, v) >= VOICE_OVERLAP_SECONDS for v in voices):
            continue
        levels = [w["level"] for w in energy if w["start"] < clip["timeline_end"] and w["end"] > clip["timeline_start"]]
        if levels and sum(levels) / len(levels) >= LOUD_LEVEL:
            problems.append(f"clip {i} holds a still shot {hold:.1f} s while the music is loud "
                            f"(level {max(levels)}); a moving shot or one more cut may fit better")
    return problems


OTHER_SCENE_SECONDS = 20.0  # a shot this far from its line in the source belongs to another scene
EARLY_LINE_SECONDS = 0.3  # a line spoken this long before its clip's shot starts belongs to the shot before


def scene_notes(voices: List[dict], shot_of: List[Optional[Tuple[float, float]]]) -> List[str]:
    """Name lines laid over a shot from another scene, so the agent checks that no one else talks there."""
    notes = []
    for v in voices:
        k = v["at_clip"]
        shot = shot_of[k] if 0 <= k < len(shot_of) else None
        if shot and (v["source_start"] > shot[1] + OTHER_SCENE_SECONDS or v["source_end"] < shot[0] - OTHER_SCENE_SECONDS):
            notes.append(f"line {v['line']} (source {v['source_start']:.1f}) plays over clip {k}, a shot from "
                         f"{shot[0]:.1f} s, another scene: its lips will not match; check on the sheet that no "
                         "other character talks there and no mouth moves to other words")
        elif shot and shot[0] - OTHER_SCENE_SECONDS <= v["source_start"] < shot[0] - EARLY_LINE_SECONDS:
            notes.append(f"line {v['line']} is spoken at {v['source_start']:.1f} s, before clip {k}'s shot starts "
                         f"({shot[0]:.1f} s): its own shot is the one before, and its voice may start over the "
                         "clip before this one")
    return notes


LINE_OVERRUN_SECONDS = 1.0  # a line running this far into the next clip is heard over another picture


def voice_overlap(clip: dict, voice: dict) -> float:
    """Return the seconds a placed line plays over a clip, on the timeline."""
    return max(0.0, min(clip["timeline_end"], voice["at"] + voice["duration"])
               - max(clip["timeline_start"], voice["at"]))


def overrun_notes(clips: List[dict], voices: List[dict], shot_of: List[Optional[Tuple[float, float]]]) -> List[str]:
    """Name lines that run on past their clip into the next one, with how long the line's shot is.

    Args:
        shot_of: Source range of each clip's shot, or `None` when unknown.
    """
    notes = []
    for v in voices:
        k = v["at_clip"]
        if not 0 <= k < len(clips) - 1:
            continue
        over = v["at"] + v["duration"] - clips[k]["timeline_end"]
        if over > LINE_OVERRUN_SECONDS:
            room = f" (its shot has {shot_of[k][1] - shot_of[k][0]:.1f} s)" if shot_of[k] else ""
            notes.append(f"line {v['line']} runs {over:.1f} s past clip {k} into clip {k + 1}; hold clip {k} "
                         f"longer{room}, or make sure clip {k + 1} shows the speaker")
    return notes


HOLDS_SLACK = 0.1  # wished holds within 10% of the chapter are scaled quietly


def holds_problem(holds: Optional[List[Optional[float]]], duration: float,
                  min_hold: Optional[float] = None) -> Optional[str]:
    """Name holds that ask for clearly more or less time than the chapter has, else `None`.

    Holds of 27.1 s for 20 s were scaled by 0.74 and the short clips, already at the
    floor, left the whole cut to the long face shots (3.2 s became 1.4 s).
    """
    given = [h for h in holds or [] if h is not None and type(h) in (int, float)]
    if not holds or not given:
        return None
    wished = math.fsum(given) + cut_min_hold(min_hold) * (len(holds) - len(given))
    if wished > duration * (1 + HOLDS_SLACK):
        extra = wished - duration
        return (f"holds ask for {wished:.1f} s but this chapter has {duration:.1f} s; take out {extra:.1f} s: "
                f"drop about {math.ceil(extra / (wished / len(holds)))} clips or shorten holds, and keep the "
                "ones that matter long")
    if len(given) == len(holds) and wished < duration * (1 - HOLDS_SLACK):
        return f"holds ask for {wished:.1f} s of {duration:.1f} s; raise them or add a shot"
    return None


def ending_problems(needs: List[int], planned_needs: List[str]) -> List[str]:
    """Check the closing shot against the agent's last planned need."""
    last = len(planned_needs) - 1
    if needs and needs[-1] != last:
        return [f'the edit ends with this chapter: its last shot must show the ending, '
                f'need {last} ("{planned_needs[last]}")']
    return []


VOICE_OVERLAP_SECONDS = 0.3  # only for the still-shot energy heuristic
