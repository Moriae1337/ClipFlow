"""Create independent voice revisions without invoking the picture solver."""

import json
from pathlib import Path

from clipflow.core.contracts.plan import EditPlan
from clipflow.core.files import write_json_atomic
from clipflow.editing.cut import agent_cut
from clipflow.editing.cut.cut_report import list_voices
from clipflow.editing.dialogue import line_placement, speech_review
from clipflow.editing.dialogue.dialogue_timing import caption_words, spoken_spans
from clipflow.editing.dialogue.speech_review import cut_artifact
from clipflow.editing.review import source_look
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog


def revise_dialogue(plan: Path, output: Path, lines: list, catalog: Path, include_words: bool = False) -> dict:
    """Replace the dialogue sidecar while keeping an immutable single-source picture plan.

    Args:
        output: New chapter plan path in an exclusive run directory.
        lines: Complete replacement list. Clip offsets default to zero without picture sync.

    Raises:
        ValueError: The inputs cannot be placed on the existing timeline.
    """
    raw = plan.read_bytes()
    edit = EditPlan.model_validate_json(raw)
    clips = json.loads(raw)["clips"]
    if not clips or edit.dialogue_overlays or len({c.asset_path for c in edit.clips}) != 1:
        raise ValueError("Use a single-source try_cut chapter before stem rendering")
    video = Path(edit.clips[0].asset_path)
    if not video.is_absolute():
        raise ValueError("Use the original try_cut chapter with absolute media paths")
    revision, analysis = None, None
    if any(not isinstance(row, dict) for row in lines):
        raise ValueError("Each dialogue selection must be an object")
    if any("source" not in row or "transcript_id" in row for row in lines):
        with SourceCatalog(catalog) as db:
            revision, analysis = source_look.transcript_snapshot(db, fingerprint_source(video))
    if any("transcript_id" in row and (not revision or row["transcript_id"] != revision) for row in lines):
        raise ValueError("transcript_id changed; refresh find_lines")
    if lines and analysis is None:
        analysis = source_look.manual_audio(video, lines)
    anchored = [dict(row, offset=0) if "at_clip" in row and "offset" not in row else row for row in lines]
    spans = line_placement.line_spans(analysis, anchored)
    _, voices, issues = line_placement.place_lines(clips, spans, [None] * len(clips))
    if issues:
        raise ValueError(", ".join(issues))
    muted = source_look.muted_spans(video) if voices else []
    for span in voices:
        if any(a <= span["source_start"] and span["source_end"] <= b for a, b in muted):
            raise ValueError(f"line {span['line']} has no source audio")
    speech = spoken_spans(analysis.model_dump(mode="json")) if analysis is not None else None
    messages = line_placement.cut_problems(clips, speech, voices)
    diagnostics = [dict(code="review_dialogue", severity="warning", message=m) for m in messages]
    check = speech_review.read(plan, ".check.json")
    check.update(dialogue_diagnostics=diagnostics)
    problems = check.get("problems", [])
    result = dict(status="problems" if problems else "ok", plan=str(output), previous_plan=str(plan),
                  problems=problems, voices=list_voices(voices), dialogue_diagnostics=diagnostics,
                  dialogue_intervals=speech_review.intervals(clips, voices), next="check_cut the new plan")
    if include_words:
        result.update(transcript_id=revision, word_time_basis="preview_seconds")
        if voices and analysis is not None:
            times = caption_words(analysis, anchored, voices, edit.music_start, edit.music_end)
            for row, words in zip(result["voices"], times):
                row.update(words)
        path = cut_artifact(output, ".words.json")
        payload = {k: result[k] for k in ("plan", "transcript_id", "word_time_basis", "voices")}
        write_json_atomic(path, payload, overwrite=False, ensure_ascii=False)
        result["words_path"] = str(path)
    chapter = agent_cut.cut_chapter(plan)
    if chapter is not None:
        write_json_atomic(cut_artifact(output, ".chapter.json"), chapter, overwrite=False, ensure_ascii=False)
    write_json_atomic(cut_artifact(output, ".check.json"), check, overwrite=False, ensure_ascii=False)
    write_json_atomic(cut_artifact(output, ".voices.json"), dict(voices=voices), overwrite=False, ensure_ascii=False)
    with output.open("xb") as file:
        file.write(raw)
    return result
