"""Find spoken lines and place them on the music."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from clipflow.core.contracts.sound.speech import MOSTLY_SPEECH
from clipflow.editing.cut.cut_notes import voice_overlap
from clipflow.editing.dialogue.voice_selection import measure
from clipflow.editing.review.source_look import inspection_state, manual_audio, transcript_snapshot
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue.transcript_search import source_speech_fraction

PathLike = Union[Path, str]


def find_lines(video: PathLike, start: float, end: float, *, catalog: PathLike,
               include_details: bool = False, selections: Optional[List[dict]] = None,
               inspect_audio: bool = False) -> Dict[str, Any]:
    """List transcript lines of a source range: index, spoken time, text and whether its timing is reliable.

    Args:
        selections: Optional exact excerpts to measure independently of a cut.
        inspect_audio: Measure speech activity and word levels for short selections.

    Raises:
        ValueError: The range is empty or a transcript selection cannot be resolved.
    """
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.dialogue.transcript_search import unreliable_segments

    if not end > start:
        raise ValueError("end must be after start")
    batch = inspection_state.get()
    if batch is not None:
        source_id, _, revision, analysis, _ = batch(video, catalog)
    else:
        with SourceCatalog(Path(catalog)) as database:
            source_id = fingerprint_source(video)
            revision, analysis = transcript_snapshot(database, source_id)
    if analysis is None:
        analysis = manual_audio(video, selections)
    broken = unreliable_segments(analysis)
    lines = []
    for index, segment in enumerate(analysis.segments):
        a = segment.words[0].start if segment.words else segment.start
        b = segment.words[-1].end if segment.words else segment.end
        if b > start and a < end and segment.text.strip():
            lines.append(dict(line=index, start=round(a, 2), end=round(b, 2), text=segment.text.strip(),
                              reliable=index not in broken))
    result: Dict[str, Any] = dict(range=[start, end], lines=lines)
    if selections is not None:
        result.update(transcript_id=revision, selections=measure(analysis, selections, LINE_TAIL_SECONDS, NEXT_WORD_GAP))
    if inspect_audio:
        from clipflow.source.dialogue.speech_levels import inspect_delivery

        reports = inspect_delivery(Path(video), analysis, selections or [], result.get("selections", []))
        if fingerprint_source(video) != source_id:
            raise ValueError("Source changed during audio inspection")
        for span, report in zip(result["selections"], reports):
            span["delivery"] = report
    if include_details:
        result["transcript_id"] = revision
        singles = [dict(segments=[row["line"]]) for row in lines]
        for row, span in zip(lines, measure(analysis, singles, LINE_TAIL_SECONDS, NEXT_WORD_GAP)):
            index = row["line"]
            row["words"] = [dict(index=i, word=w.word, start=w.start, end=w.end)
                            for i, w in enumerate(analysis.segments[index].words)]
            row.update(
                timing_basis="words" if analysis.segments[index].words else "segment",
                unreliable_reason=broken.get(index),
                single_line={key: round(span[key], 6) for key in ("source_start", "source_end", "duration")},
            )
    return result


def line_spans(analysis: Any, lines: List[dict]) -> List[dict]:
    """Resolve padded source spans with either a clip index or a start in original song seconds.

    Raises:
        ValueError: A malformed line, an unknown segment or a span the phrase policy refuses.
    """
    from clipflow.editing.dialogue.voice_selection import resolve

    return resolve(analysis, lines, LINE_TAIL_SECONDS, NEXT_WORD_GAP)


SYNC_TOLERANCE = 0.15  # seconds a mouth may drift from its voice before it reads as out of sync


def sync_clip(clip: dict, line: dict, shot: Tuple[float, float]) -> Tuple[dict, float]:
    """Shift a clip inside its own shot so the line's mouth matches its voice.

    Returns:
        The shifted clip and how many seconds it still misses the line's start.
    """
    length = clip["source_end"] - clip["source_start"]
    start = max(shot[0], min(line["source_start"], shot[1] - 1 / 30 - length))
    return dict(clip, source_start=start, source_end=start + length), abs(start - line["source_start"])


def requires_normal_speed(clip: dict, voice: dict) -> bool:
    """Return whether a placed voice overlaps its own source footage."""
    source_overlap = (
        clip["source_end"] > voice["source_start"]
        and clip["source_start"] < voice["source_end"]
    )

    return source_overlap and voice_overlap(clip, voice) > 0.0


def in_sync(clip: dict, voice: dict) -> bool:
    """Tell whether a clip shows the voice's own source moment at the time the voice plays it."""
    overlaps = clip["source_end"] > voice["source_start"] and clip["source_start"] < voice["source_end"]
    drift = (clip["timeline_start"] - voice["at"]) - (clip["source_start"] - voice["source_start"])
    return overlaps and abs(drift) <= SYNC_TOLERANCE


def cut_problems(clips: List[dict], speech: Optional[List[Tuple[float, float]]],
                 voices: Sequence[dict] = ()) -> List[str]:
    """Name what is wrong with a timed cut, in words the agent can act on.

    Args:
        voices: Placed lines with `at` (timeline second), `duration` and their source span.
    """
    return cut_findings(clips, speech, voices)[0]


def _voice_order(clips: List[dict], voices: Sequence[dict]) -> List[str]:
    """Find lines that run past the edit or into the next line."""
    end = max((c.get("timeline_end", 0.0) for c in clips), default=0.0)
    ordered = sorted(voices, key=lambda v: v["at"])
    problems = [f"line {v['line']} ends {v['at'] + v['duration'] - end:.1f} s after the edit; "
                "start it at an earlier clip or drop it"
                for v in ordered if v["at"] + v["duration"] > end + 0.01]
    return problems + [f"line {b['line']} starts {a['at'] + a['duration'] - b['at']:.1f} s before line "
                       f"{a['line']} ends; move one of them"
                       for a, b in zip(ordered, ordered[1:]) if a["at"] + a["duration"] > b["at"] + 0.01]


def _silent_mouth(i: int, share: float, quiet: Optional[Tuple[float, float]],
                  said: List[int]) -> Tuple[str, Optional[dict]]:
    """Name every way out of a clip that talks with no voice, and its own line when the source has one.

    As a softer note this was skipped, and "pick a quieter shot" alone left silent mouths in the edit.
    """
    offer = dict(segments=[said[0], said[-1]], at_clip=i) if said else None
    ways = [f"give it its line ({json.dumps(offer)})"] if offer else []
    ways += [f"trim it to its quiet part ({quiet[0]:.2f}-{quiet[1]:.2f} s)"] if quiet else []
    ways += ["pick another shot"]
    return (f"clip {i} talks in the source ({share:.0%}) and is silent here: "
            + (", ".join(ways[:-1]) + ", or " if len(ways) > 1 else "") + ways[-1]
            + "; verify visible speech in motion with check_cut"), offer


def _clip_finding(i: int, clip: dict, speech: List[Tuple[float, float]], voices: Sequence[dict],
                  spoken: Sequence[Tuple[int, float, float]]) -> Tuple[Optional[str], Optional[dict]]:
    """Return the first mismatch between a clip's mouth and the voices over it, with a line to offer."""
    if clip.get("speed", 1.0) != 1.0:
        locked = next((v for v in voices if requires_normal_speed(clip, v)), None)
        if locked is not None:
            return (f"clip {i} plays its own line {locked['line']} "
                    f"at {clip['speed']:g}x; use 1.0x to preserve lip sync"), None
    source = clip["source_start"], clip["source_end"]
    synced = [v for v in voices if in_sync(clip, v)]
    exempt = [(v["source_start"], v["source_end"]) for v in synced]
    share = source_speech_fraction(*source, speech, exempt=exempt)
    own = [v for v in voices if source[1] > v["source_start"] and source[0] < v["source_end"] and v not in synced]
    under = [v for v in voices if v["at"] < clip["timeline_end"] and clip["timeline_start"] < v["at"] + v["duration"]]
    if share >= MOSTLY_SPEECH and own:
        return (f"clip {i} is line {own[0]['line']}'s own shot but its mouth is off the voice; "
                f"start line {own[0]['line']} at this clip or use another shot"), None
    if share >= MOSTLY_SPEECH and under:
        return (f"clip {i} shows another mouth talking ({share:.0%}) under line "
                f"{under[0]['line']}; pick a quiet shot"), None
    # Talk the edit plays no voice over: a line heard over part of the clip covers only that part.
    rate = clip.get("speed", 1.0)
    heard = [((max(v["at"], clip["timeline_start"]) - clip["timeline_start"]) * rate + source[0],
              (min(v["at"] + v["duration"], clip["timeline_end"]) - clip["timeline_start"]) * rate + source[0])
             for v in under]
    silent = source_speech_fraction(*source, speech, exempt=exempt + heard)
    if silent >= SILENT_MOUTH_SHARE and silent * (source[1] - source[0]) >= SILENT_MOUTH_SECONDS:
        said = [n for n, a, b in spoken if b > source[0] and a < source[1]]
        return _silent_mouth(i, silent, quiet_part(*source, speech, exempt), said)
    # A clip that talks too little as a whole can still have its mouth open exactly where the voice plays.
    for v, (source_a, source_b) in zip(under, heard):
        a, b = max(v["at"], clip["timeline_start"]), min(v["at"] + v["duration"], clip["timeline_end"])
        if v in synced or b <= a:
            continue
        part = source_speech_fraction(source_a, source_b, speech, exempt=exempt)
        if part >= MOSTLY_SPEECH:
            return (f"clip {i} shows another mouth talking ({part:.0%}) while line {v['line']} plays "
                    f"over it ({a:.1f}-{b:.1f} s); pick a quiet shot or move the line"), None
    return None, None


def cut_findings(clips: List[dict], speech: Optional[List[Tuple[float, float]]],
                 voices: Sequence[dict] = (), spoken: Sequence[Tuple[int, float, float]] = ()) -> Tuple[List[str], List[dict]]:
    """Return problems and candidate source lines in clip order.

    Args:
        spoken: `(line, start, end)` of the source's transcript lines in source seconds, as find_lines
            numbers them.
    """
    found = [_clip_finding(i, clip, speech or [], voices, spoken) for i, clip in enumerate(clips)]
    return (_voice_order(clips, voices) + [problem for problem, _ in found if problem],
            [offer for _, offer in found if offer])


EDGE_SECONDS = 0.25  # a cut this close to a clip's edge leaves a few frames of another shot: a flicker
EDGE_MARGIN = 0.1  # OpenCV times can trail the render's seek by a frame or two; slide past them


def clear_edges(clip: dict, shot: Optional[Tuple[float, float]], k: int, synced: List[dict]
                ) -> Tuple[dict, Optional[str]]:
    """Slide a clip inside its shot off a picture cut near its start or end, keeping its length.

    Args:
        shot: The kept source range the clip may move in.
        synced: Lines in sync with this clip; a slide that would lose their sync is not made.

    Returns:
        The slid clip with what was done; the same clip with a note when it cannot move; or the same clip with
        `None` when no edge shows another shot.
    """
    from clipflow.source.scenes.cards import find_inner_cuts

    a, b = clip["source_start"], clip["source_end"]
    try:
        tail = [c for c in find_inner_cuts(clip["asset_path"], max(a, b - 2 * EDGE_SECONDS), b + 0.01, edge=0)
                if c > b - EDGE_SECONDS]
        head = [c for c in find_inner_cuts(clip["asset_path"], a, min(b, a + 2 * EDGE_SECONDS), edge=0)
                if c < a + EDGE_SECONDS]
    except ValueError:
        return clip, None
    # Clips ended on 1-2 frames of the next shot, a flicker at two cuts of a good edit.
    shift = -(b - tail[0] + EDGE_MARGIN) if tail else (head[-1] - a + EDGE_MARGIN) if head else 0.0
    if not shift:
        return clip, None
    side = "end" if tail else "start"
    moved = dict(clip, source_start=a + shift, source_end=b + shift)
    room = shot is not None and shot[0] - 0.05 <= a + shift and b + shift <= shot[1] + 0.05
    if room and all(in_sync(moved, v) for v in synced):
        return moved, (f"clip {k} slid {abs(shift):.2f} s {'earlier' if shift < 0 else 'later'} in its shot to leave "
                       f"out another shot's frames at its {side}")
    at = tail[0] if tail else head[-1]
    return clip, (f"clip {k} shows another shot's frames at its {side} (a cut at {at:.2f} s): a flicker; trim it "
                  "to stay inside one picture or pick another part of the shot")


LINE_TAIL_SECONDS = 0.5  # a line may ring on this long after its last word, over the next clip if need be
NEXT_WORD_GAP = 0.05  # and stops this long before the next spoken word


SILENT_MOUTH_SHARE = 0.4  # a clip talking this much of its length reads as a mouth moving with no voice
SILENT_MOUTH_SECONDS = 0.5  # less talk than this is a breath or noise, not a sentence


def quiet_part(start: float, end: float, speech: List[Tuple[float, float]],
               exempt: Sequence[Tuple[float, float]] = ()) -> Optional[Tuple[float, float]]:
    """Return the longest stretch of `[start, end)` with no speech, at least 0.5 s, or `None`."""
    talk = sorted((max(a, start), min(b, end)) for a, b in speech if b > start and a < end
                  and not any(x <= a and b <= y for x, y in exempt))
    best, at = None, start
    for a, b in [*talk, (end, end)]:
        if a - at >= SILENT_MOUTH_SECONDS and (best is None or a - at > best[1] - best[0]):
            best = (at, a)
        at = max(at, b)
    return best


def order_notes(clips: List[dict]) -> List[str]:
    """Name clips that go back in the source, so the agent can check the story does not contradict itself."""
    # A hard order made the agent take longer shots with captions at their edges.
    return [f"clip {i} goes back {clips[i - 1]['source_start'] - c['source_start']:.1f} s in the source; "
            "make sure it does not contradict what the viewer already saw"
            for i, c in enumerate(clips) if i and c["source_start"] < clips[i - 1]["source_start"]]


def place_lines(clips: List[dict], lines: List[dict], shot_of: List[Optional[Tuple[float, float]]]
                ) -> Tuple[List[dict], List[dict], List[str]]:
    """Sync clip-bound lines to their shots and place independent voices at their song times.

    Args:
        shot_of: Source range of each clip's shot, or `None` when unknown.

    Returns:
        The clips, the placed voices and problems found while placing.

    Raises:
        ValueError: An explicit song time falls outside the timed clips.
    """
    clips, voices, problems = [dict(c) for c in clips], [], []
    for line in lines:
        if "relative_clip" in line:
            k = line["relative_clip"]
            if not 0 <= k < len(clips):
                raise ValueError(f"line {line['line']}: unknown at_clip {k}")
            line = dict(line, at_music=clips[k]["timeline_start"] + line["offset"])
        if "at_music" in line:
            at = line["at_music"]
            if "word_sync" in line:
                origin, stop = clips[0]["timeline_start"], clips[-1]["timeline_end"]
                if at < origin - 1e-9 or at + line["duration"] > stop + 1e-9:
                    raise ValueError(f"line {line['line']}: word_sync would trim the selection. "
                                     "Change the target, padding or word_range.")
                at = max(origin, at)
                sync = line["word_sync"]
                # Match the mixer's millisecond delay without changing the requested picture timing.
                predicted = origin + round((at - origin) * 1000) / 1000 + sync["source_time"] - line["source_start"]
                line = dict(line, at_music=at, word_sync=dict(
                    sync, predicted_song_time=round(predicted, 9),
                    delay_error_ms=round((predicted - sync["at_music"]) * 1000, 6)))
            # The covering clip provides review context only. It never drives this voice's timing.
            index = next((i for i, c in enumerate(clips) if c["timeline_start"] <= at < c["timeline_end"]), None)
            if index is None:
                raise ValueError(f"line {line['line']}: at_music {at} falls outside the timed clips")
            voices.append(dict(line, at=at, at_clip=index))
            continue
        k = line["at_clip"]
        if not 0 <= k < len(clips):
            problems.append(f"line {line['line']}: at_clip {k} is not in this cut of {len(clips)} clips")
            continue
        shot = shot_of[k]
        at = clips[k]["timeline_start"]
        if shot and shot[0] < line["source_end"] and line["source_start"] < shot[1]:
            clips[k], _ = sync_clip(clips[k], line, shot)
            # A line late in its shot could not start at the clip's start, and "give it a longer
            # piece" made it worse (0.5 -> 3.2 s off), so the agent dropped lines. The voice starts inside the clip;
            # a line begun in the shot before leads in under the previous clip (a J-cut), never before the cut.
            at = max(clips[0]["timeline_start"], at + line["source_start"] - clips[k]["source_start"])
        voices.append(dict(line, at=at))
    return clips, voices, problems
