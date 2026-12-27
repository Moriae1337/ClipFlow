"""Save a finished cut beside its output and describe it to the agent."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.files import write_json_atomic
from clipflow.editing.cut.cut_notes import (
    source_used,
    voice_overlap,
)
from clipflow.editing.dialogue import speech_review
from clipflow.editing.review.source_look import (
    SHOT_ID_CHARS,
    cut_sheets,
)
from clipflow.source.dialogue.transcript_search import source_speech_fraction

if TYPE_CHECKING:
    from clipflow.editing.cut.cut_attempt import CutAttempt


def save_cut(cut: CutAttempt):
    """Write the final plan with its voices, check result and chapter beside the output."""
    output = Path(cut.output)
    if cut.voices or cut.fixed or cut.aligned or cut.curves:
        # Keep the final source ranges after event placement and dialogue checks.
        write_json_atomic(cut.plan_path, dict(cut.plan, clips=cut.clips), ensure_ascii=False)
    if cut.voices:
        write_json_atomic(output.with_suffix(speech_review.VOICES), dict(voices=cut.voices), ensure_ascii=False,
                          overwrite=False)
    write_json_atomic(output.with_suffix(speech_review.CHECK),
                      dict(status="problems" if cut.problems else "ok", problems=cut.problems,
                           range_indices=cut.range_indices, dialogue_diagnostics=cut.diagnostics),
                      overwrite=False)
    write_json_atomic(output.with_suffix(speech_review.CHAPTER),
                      dict(brief=cut.brief, story=cut.story, needs=cut.planned_needs,
                           clip_needs=cut.clip_needs, final=cut.final, saws=[m["saw"] for m in cut.moments],
                           **({"events": list(cut.aligned.values())} if cut.aligned else {})),
                      ensure_ascii=False, overwrite=False)


def describe_cut(cut: CutAttempt) -> Dict[str, Any]:
    """Describe the finished cut to the agent."""
    clips, voices = cut.clips, cut.voices
    sheets = cut_sheets([(c["asset_path"], c["source_start"], c["source_end"]) for c in clips])
    listed_voices = list_voices(voices)
    extra = dict(dialogue_diagnostics=cut.diagnostics) if cut.diagnostics else {}
    slow = [i for i, clip in enumerate(clips)
            if clip.get("speed", 1) < 1 and not clip.get("time_map")
            and not any(voice_overlap(clip, voice) > 0 for voice in voices)]
    if slow:
        extra["picture_review"] = {
            "constant_slow_clips": slow,
            "review": "Speed alone uses source frames. If continuous motion stutters, compare interpolation='rife' "
                      "in those try_cut retiming entries. Retain other overrides and check speech and cuts.",
        }
    if voices:
        extra["dialogue_intervals"] = speech_review.intervals(clips, voices)
    if cut.cut_times is not None:
        extra["cut_report"] = _cut_offsets(cut)
    if cut.word_snapshot is not None:
        from clipflow.editing.dialogue.dialogue_timing import caption_words

        extra.update(word_time_basis="preview_seconds", transcript_id=cut.word_snapshot["revision"])
        if voices:
            origin = cut.plan.get("music_start", cut.music_start)
            stop = cut.plan.get("music_end", origin + cut.duration)
            timings = caption_words(cut.evidence.transcript, cut.lines or [], voices, origin, stop)
            for index, row in enumerate(listed_voices):
                row.update(timings[index])
    # Chapter 3 spent the story's ending and chapter 4 went back 221 s; show how far the song got.
    end = max((s["candidate"]["source_end"] for s in cut.evidence.shots), default=0.0)
    return dict(status="problems" if cut.problems else "ok", brief=cut.brief, story=cut.story,
                problems=cut.problems, notes=cut.notes, fixed=cut.fixed, plan=str(cut.plan_path),
                clips=_listed_clips(cut), voices=listed_voices,
                source_used=source_used(clips, cut.earlier, end), sheets=sheets, **extra)


def _listed_clips(cut: CutAttempt) -> List[dict]:
    """List each clip with its shot, times, speed, need and what it shows."""
    starts = {v["at_clip"]: v["line"] for v in cut.voices}
    speech, rows = cut.evidence.speech, []
    for i, (clip, owner, need) in enumerate(zip(cut.clips, cut.owners, cut.clip_needs)):
        row = dict(scene=i, shot=owner[2][:SHOT_ID_CHARS] if owner else None)
        if cut.speeds is not None or cut.ramps:
            row.update(requested_speed=cut.requested[i], speed=cut.rates[i])
        if i in cut.curves:
            row["ramp"] = cut.curves[i].model_dump()
        row.update(
            at=[round(clip["timeline_start"], 2), round(clip["timeline_end"], 2)],
            source=[round(clip["source_start"], 2), round(clip["source_end"], 2)],
            speech=source_speech_fraction(clip["source_start"], clip["source_end"], speech) if speech else None,
            need=cut.planned_needs[need] if need is not None else None)
        if need is not None and need < len(cut.moments):
            row["saw"] = cut.moments[need]["saw"]
        if cut.ideals and owner and owner[3] is not None:
            row["wanted"] = cut.ideals[owner[3]]
        if i in cut.aligned:
            row["event"] = cut.aligned[i]
        if i in starts:
            row["line_starts"] = starts[i]
        rows.append(row)
    return rows


def _cut_offsets(cut: CutAttempt) -> List[dict]:
    """Compare each requested cut time with the preview frame it landed on."""
    fps, origin, cuts = cut.timing["timing"]["fps"], cut.plan["music_start"], []
    for i, target in enumerate(cut.cut_times or []):
        if target is None:
            continue
        at = cut.clips[i]["timeline_end"]
        frame = preview_frame(at, origin, fps)
        preview = origin + frame / fps
        cuts.append(dict(after_clip=i, requested_song_time=target, timeline_time=at,
                         preview_frame=frame, fps=fps, preview_song_time=round(preview, 6),
                         offset_ms=round((preview - target) * 1000, 3)))
    return cuts


def list_voices(voices: List[dict]) -> List[dict]:
    """Include exact song and source times alongside legacy display values."""
    listed = []
    for v in voices:
        row = dict(line=v["line"], text=v["text"], at=v["at"] if "at_music" in v else round(v["at"], 2),
                   duration=round(v["duration"], 2), at_clip=v["at_clip"], source_start=v["source_start"],
                   source_end=v["source_end"], song_start=v["at"], song_end=v["at"] + v["duration"])
        row.update({key: v[key] for key in ("at_music", "offset", "relative_clip", "gain", "duck_db", "audio", "word_sync")
                    if key in v})
        listed.append(row)
    return listed
