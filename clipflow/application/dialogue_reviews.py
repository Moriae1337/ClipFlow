"""Build resumable source-backed dialogue reviews with bounded model dispatches."""

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

from clipflow.application.editing.attempts import answer_check
from clipflow.application.editing.cache import cached_catalog_request
from clipflow.application.editing.job import CatalogJob, _BudgetExhausted
from clipflow.catalog.cache import description_lock, fingerprint_source
from clipflow.dialogue.models import DialogueMomentSelection
from clipflow.dialogue.preparation.moments import MomentTooLong, PreparedMomentReview
from clipflow.dialogue.reviews import export_moment_audio, moment_review_html
from clipflow.infrastructure.json_io import write_json_atomic


def build_dialogue_review(
    video,
    analysis,
    directory,
    *,
    provider,
    cache_root,
    max_model_requests=8,
    max_duration=20,
    export_audio=True,
    speaker_attribution=None,
    retrieval=None,
    check_cancelled=None,
    preselected_retrieval=None,
):
    """Save a review without assembling a voice story or certifying semantic quality.

    :param max_model_requests: Cumulative dispatch ceiling across resumes of this directory.
    """
    if type(max_model_requests) is not int or not 0 <= max_model_requests <= 100:
        raise ValueError("Use 0-100 model requests")
    if preselected_retrieval is not None and retrieval is None:
        raise ValueError("preselected_retrieval requires retrieval configuration")
    check = check_cancelled or (lambda: None)
    check()
    analysis = analysis.model_copy(deep=True)
    speaker_attribution = deepcopy(speaker_attribution)
    retrieval = deepcopy(retrieval)
    video, directory = Path(video).resolve(), Path(directory).resolve()
    if Path(analysis.file_path).resolve() != video:
        raise ValueError("Transcript belongs to a different source")
    source_id = fingerprint_source(video)
    prepared = None
    requests = []
    if retrieval is None:
        prepared = PreparedMomentReview(
            analysis, source_id, max_duration=max_duration, speaker_attribution=speaker_attribution
        )
        requests = prepared.requests
    else:
        from clipflow.dialogue.preparation.validation import validate_transcript
        from clipflow.dialogue.retrieval.lexical import normalize_transcript_ids
        from clipflow.dialogue.retrieval.requests import validate_retrieval_constraints
        from clipflow.dialogue.speakers import transcript_digest, validate_attribution

        validate_retrieval_constraints(
            retrieval["brief"], retrieval["target_duration_seconds"], retrieval["voice_budget_seconds"]
        )
        if type(max_duration) not in (int, float) or not math.isfinite(max_duration) or max_duration <= 0:
            raise ValueError("Moment duration must be finite and positive")
        validate_transcript(analysis)
        expected_transcript_id = f"{source_id}:{transcript_digest(analysis)}"
        if normalize_transcript_ids(retrieval["transcript_ids"]) != (expected_transcript_id,):
            raise ValueError("Moment review requires exactly its original source revision")
        if speaker_attribution is not None:
            validate_attribution(speaker_attribution, analysis, source_id)
    identity = dict(
        version=1,
        source_id=source_id,
        transcript=analysis.model_dump(mode="json"),
        provider=provider.name,
        model=provider.model,
        max_duration=max_duration,
        export_audio=export_audio,
        requests=[
            dict(
                prompt=r.system_prompt,
                storyboard=r.storyboard,
                schema=DialogueMomentSelection.model_json_schema(),
            )
            for r in requests
        ],
    )
    if retrieval is not None:
        identity.update(version=2, retrieval=retrieval, speaker_attribution=speaker_attribution)
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "state.json"
    with description_lock(state_path):
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["identity"] != identity:
                raise ValueError("Review source or configuration changed")
        else:
            state = dict(identity=identity, attempts=[], stages={}, published={})
        job = CatalogJob(directory, state_path, state)
        job.save()
        if state["stages"].get("moments", {}).get("sha256"):
            report, data = job.step("moments", lambda path: None)
            return job.result(
                "insufficient_context"
                if data.get("retrieval", {}).get("status") == "insufficient_context"
                else "review_ready",
                report=str(report),
                review=str(directory / "index.html"),
                moment_count=len(data["moments"]),
            )
        limited = job.budgeted_provider(provider, max_model_requests)
        moments = []
        retrieval_data = None
        if retrieval is not None:
            from clipflow.application.dialogue_retrieval import select_retrieved_dialogue
            from clipflow.dialogue.models import DialogueMoment, DialogueOption

            if preselected_retrieval is not None:
                selected = preselected_retrieval
            else:
                try:
                    selected = select_retrieved_dialogue(
                        Path(retrieval["catalog_path"]),
                        retrieval["transcript_ids"],
                        retrieval.get("keywords"),
                        retrieval["brief"],
                        target_duration_seconds=retrieval["target_duration_seconds"],
                        voice_budget_seconds=min(max_duration, retrieval["voice_budget_seconds"]),
                        provider=limited,
                        cache_root=Path(cache_root),
                        music_context=retrieval.get("music_context"),
                        check_cancelled=check,
                        speaker_attributions=(
                            {expected_transcript_id: speaker_attribution}
                            if speaker_attribution is not None
                            else None
                        ),
                    )
                except _BudgetExhausted:
                    return job.result("budget_exhausted")
            if selected["status"] not in ("candidates_ready", "insufficient_context"):
                return job.result(
                    selected["status"], retrieval={k: v for k, v in selected.items() if k != "excerpts"}
                )
            retrieval_data = {k: v for k, v in selected.items() if k != "excerpts"}
            retrieval_data["candidate_budget_seconds"] = min(max_duration, retrieval["voice_budget_seconds"])
            source_segments = tuple(
                dict(segment_index=i, text=s.text, start=s.start, end=s.end)
                for i, s in enumerate(analysis.segments)
            )
            for proposal, span in selected["excerpts"]:
                if proposal.transcript_id != expected_transcript_id:
                    raise ValueError("Retrieved moment belongs to another source revision")
                w_suffix = (
                    f"_w{span.word_range[0]}_{span.word_range[1]}" if span.word_range is not None else ""
                )
                option = DialogueOption(
                    cue_id=f"retrieved_v1_{hashlib.sha256(proposal.transcript_id.encode()).hexdigest()[:16]}_{span.indexes[0]}_{span.indexes[-1]}{w_suffix}",
                    source_id=source_id,
                    text=span.text,
                    source_start=span.start,
                    source_end=span.end,
                    source_video_path=analysis.file_path,
                    source_duration=analysis.duration,
                    confidence=span.confidence,
                    source_segments=source_segments,
                    segment_indexes=span.indexes,
                )
                moments.append(
                    DialogueMoment(
                        option,
                        proposal.meaning,
                        proposal.context_status,
                        tuple(proposal.context_segment_indexes),
                        proposal.context_explanation,
                    )
                )
            job.save()
        else:
            assert prepared is not None
            for index, request in enumerate(requests):
                request = replace(request, answer_check=answer_check(
                    lambda raw, i=index, r=request: prepared.materialize(i, r, raw)))
                try:
                    check()
                    raw, _ = cached_catalog_request(cache_root, request, limited, "dialogue-moments")
                    check()
                    try:
                        found = prepared.materialize(index, request, raw)
                    except MomentTooLong as error:
                        # Live 2ab98f79: one of two moments ran 25.9 s over the 20 s limit and failed
                        # the whole job. Re-ask once; a second long moment is left out, not the job.
                        raw, _ = cached_catalog_request(
                            cache_root, request, limited, "dialogue-moments", repair_hint=str(error)
                        )
                        check()
                        found = prepared.materialize(index, request, raw, drop_long=True)
                    moments.extend(found)
                    job.save()
                except _BudgetExhausted:
                    return job.result(
                        "budget_exhausted", completed_windows=index, total_windows=len(requests)
                    )

        def publish(path):
            check()
            if fingerprint_source(video) != source_id:
                raise ValueError("Review source changed during selection")
            artifacts = {}
            entries = []
            for moment in moments:
                entry = asdict(moment)
                entry["audio_status"] = "not_requested"
                if export_audio:
                    filename = moment.option.cue_id + ".wav"
                    target = directory / filename
                    if target.is_symlink():
                        raise ValueError("Audition artifact changed to a symlink")
                    export_moment_audio(video, moment.option.source_start, moment.option.source_end, target)
                    artifacts[filename] = hashlib.sha256(target.read_bytes()).hexdigest()
                    entry.update(audio=filename, audio_status="exported_original_mix")
                entries.append(entry)
            report = dict(
                selection_provider=provider.name,
                selection_model=provider.model,
                source=str(video),
                source_id=source_id,
                moments=entries,
                outcome="moments_found" if entries else "no_moments",
                semantic_approval=False,
                transcript=analysis.model_dump(mode="json"),
            )
            if retrieval_data is not None:
                report["retrieval"] = retrieval_data
                report["voice_budget_seconds"] = retrieval["voice_budget_seconds"]
                report["music_context"] = retrieval.get("music_context")
            review = directory / "index.html"
            if speaker_attribution is not None:
                report["speaker_attribution"] = speaker_attribution
            if review.is_symlink():
                raise ValueError("Review artifact changed to a symlink")
            review.write_text(moment_review_html(report), encoding="utf-8")
            if fingerprint_source(video) != source_id:
                raise ValueError("Review source changed during audio export")
            artifacts[review.name] = hashlib.sha256(review.read_bytes()).hexdigest()
            write_json_atomic(path, dict(**report, artifacts=artifacts), ensure_ascii=False)

        report, data = job.step("moments", publish)
        return job.result(
            "insufficient_context"
            if data.get("retrieval", {}).get("status") == "insufficient_context"
            else "review_ready",
            report=str(report),
            review=str(directory / "index.html"),
            moment_count=len(moments),
        )
