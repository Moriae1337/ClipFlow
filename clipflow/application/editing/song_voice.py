"""Choose one story of original voice lines for a whole song, before its chapters are planned."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from clipflow.infrastructure.json_io import write_json_atomic

def block_of(seconds: float, block_map: Dict[str, Any]) -> int:
    """Return the index of the mapped block that holds a source second."""
    indexes = [b["index"] for b in block_map["blocks"]]
    return min(max(int(seconds // block_map["block_seconds"]), min(indexes)), max(indexes))


def _finish(directory: Path, result: Dict[str, Any]) -> Dict[str, Any]:
    write_json_atomic(directory / "song.voice.json", result, ensure_ascii=False)
    return dict(result, path=str(directory / "song.voice.json"))


def song_voice_story(
    video,
    audio,
    catalog_path,
    brief: str,
    block_map: Dict[str, Any],
    *,
    provider,
    directory,
    episode_map: Optional[Dict[str, Any]] = None,
    voice_budget_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Pick one ordered story of source lines for the whole song, with the whole source as context.

    Lines are chosen from the transcript; shots and music placement come later, per chapter.

    :param voice_budget_seconds: Most line seconds; ``None`` makes the whole song the ceiling, as in a short
        edit, and the story chooses how much voice it needs.
    :returns: ``status`` (``ready`` or ``no_usable_voice`` with its ``stage``); when ready, ``lines`` in
        story order with source seconds and block index, and the ``transcript`` voiced chapters reuse.
        The same is written to ``song.voice.json``.
    """
    from clipflow.application.dialogue_reviews import build_dialogue_review
    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review
    from clipflow.application.editing.dialogue_generation import measure_dialogue_music_window
    from clipflow.application.editing.map_outline import CHAPTER_SECONDS
    from clipflow.application.editing.story_overview import story_overview
    from clipflow.application.sources.preparation import ensure_transcript
    from clipflow.contracts.speech import SpeechAnalysis
    from clipflow.music import analyze_music_with_activity

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    length = analyze_music_with_activity(str(audio)).music.duration
    song = measure_dialogue_music_window(audio, length, include_music_context=True)
    # Unrounded: line search refuses a budget even 0.05 s past the song (live 742f98dc).
    budget = min(voice_budget_seconds or length, length)
    document, transcript_id = ensure_transcript(video, catalog_path)
    analysis = SpeechAnalysis.model_validate(document)
    # Voiced chapters read this file instead of transcribing the whole source once each.
    transcript = directory / "transcript.json"
    write_json_atomic(transcript, document, ensure_ascii=False)
    moments = build_dialogue_review(
        video, analysis, directory / "moments", provider=provider, cache_root=directory / "cache",
        max_model_requests=100, max_duration=budget,
        retrieval=dict(
            catalog_path=str(catalog_path), transcript_ids=[transcript_id], keywords=None, brief=brief,
            target_duration_seconds=length, voice_budget_seconds=budget,
            voice_budget_source="explicit" if voice_budget_seconds else "default_edit_length",
            music_context=song["music_context"],
        ),
    )
    if moments["status"] != "review_ready" or moments["moment_count"] == 0:
        return _finish(directory, dict(status="no_usable_voice", stage="moments"))
    found = json.loads(Path(moments["report"]).read_text(encoding="utf-8"))
    overview = story_overview(
        block_map, episode_map, focus_seconds=[m["option"]["source_start"] for m in found["moments"]]
    )
    stories = build_dialogue_story_review(
        moments["report"], brief, directory / "stories", provider=provider, cache_root=directory / "cache",
        max_model_requests=100, overview_context=overview,
    )
    if stories["status"] != "review_ready":
        return _finish(directory, dict(status="no_usable_voice", stage="stories"))
    story = json.loads(Path(stories["report"]).read_text(encoding="utf-8"))
    by_id = {m["option"]["cue_id"]: m["option"] for m in story["moments"]}

    # Live 4d64: a 31.4 s exchange led the best story, but one chapter holds at most 30 s.
    def fits(beat):
        option = by_id[beat["cue_id"]]
        return option["source_end"] - option["source_start"] <= CHAPTER_SECONDS[1]

    # Proposals come best first (story prompt); music fit happens per chapter, later.
    chosen = next((s for s in story["stories"] if all(fits(b) for b in s["proposal"]["beats"])),
                  story["stories"][0])
    beats = [b for b in chosen["proposal"]["beats"] if fits(b)]
    if not beats:
        return _finish(directory, dict(status="no_usable_voice", stage="line_length"))
    lines = [
        dict(cue_id=beat["cue_id"], text=by_id[beat["cue_id"]]["text"],
             source_start=by_id[beat["cue_id"]]["source_start"], source_end=by_id[beat["cue_id"]]["source_end"],
             block_index=block_of(by_id[beat["cue_id"]]["source_start"], block_map))
        for beat in beats
    ]
    return _finish(directory, dict(status="ready", voice_budget_seconds=budget, lines=lines,
                                   moments=moments["report"], stories=stories["report"],
                                   transcript=str(transcript)))


def chapter_story(song_stories, cue_ids: Sequence[str], directory) -> Path:
    """Write a ``stories.json`` that tells only one chapter's lines of the song's story, in story order.

    Lines of earlier chapters were heard before this chapter, so context links to them are dropped.

    :raises ValueError: A line is not in the song's story, or the song's story changed since this chapter.
    """
    from clipflow.application.dialogue_story_reviews import load_story_review
    from clipflow.application.editing.job import CatalogJob, _digest
    from clipflow.catalog.cache import description_lock
    from clipflow.dialogue.reviews import export_story_audio

    song_stories, directory = Path(song_stories).resolve(), Path(directory).resolve()
    data, origin = load_story_review(song_stories)
    wanted = set(cue_ids)
    # The song may have taken a later story whose lines fit its chapters.
    story = next((s for s in data["stories"] if wanted <= {b["cue_id"] for b in s["proposal"]["beats"]}),
                 data["stories"][0])
    beats = [dict(b, context_cue_ids=[c for c in b["context_cue_ids"] if c in wanted] or [b["cue_id"]])
             for b in story["proposal"]["beats"] if b["cue_id"] in wanted]
    if len(beats) != len(wanted):
        raise ValueError("Chapter lines must come from the song's story")
    chapter = dict(data, artifacts={}, rejected_proposals=[],
                   stories=[dict(proposal=dict(story["proposal"], beats=beats), audio_status="not_exported")])
    song_state = json.loads((song_stories.parent / "state.json").read_text(encoding="utf-8"))
    identity = dict(song_state["identity"], song_story_sha256=_digest(song_stories), cue_ids=list(cue_ids))
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "state.json"
    with description_lock(state_path):
        state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists()
                 else dict(identity=identity, attempts=[], stages={}, published={}))
        if state["identity"] != identity:
            raise ValueError("The song's story changed; plan this chapter again")
        by_id = {m["option"]["cue_id"]: m for m in data["moments"]}

        def write(path):
            # Music fit hears only this chapter's lines, so the chapter gets its own audition.
            audio = directory / "story-1.wav"
            export_story_audio([origin.parent / by_id[b["cue_id"]]["audio"] for b in beats], audio)
            chapter["stories"][0].update(audio=audio.name, audio_status="exported_original_mix")
            chapter["artifacts"] = {audio.name: _digest(audio)}
            write_json_atomic(path, chapter, ensure_ascii=False, overwrite=False)

        CatalogJob(directory, state_path, state).step("stories", write)
    return directory / "stories.json"
