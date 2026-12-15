"""Publish original transcripts with reusable source-scoped voice and identity evidence."""

import html
import json
import math
from pathlib import Path

from clipflow.catalog import fingerprint_source
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue import diarize_source
from clipflow.dialogue.speakers import (
    SpeakerIdentities,
    apply_identity_response,
    attribute_speech,
    bind_references,
    prepare_identity_request,
    validate_attribution,
)
from clipflow.infrastructure.json_io import write_json_atomic


def review_source_speakers(workspace, video, transcript_id, *, catalog_path=None, turns_path=None,
                           segmentation_model=None, embedding_model=None, num_speakers=None,
                           threshold=None):
    """Publish a local voice review for an explicitly pinned prepared source."""
    from uuid import uuid4

    from clipflow.catalog import SourceCatalog
    from clipflow.dialogue.store import get_transcript, latest_transcript_id

    def local_file(value, suffix):
        path = workspace.contained(workspace.root / value)
        if path.suffix.lower() != suffix or not path.is_file():
            raise ValueError(f"Expected a workspace {suffix} file")
        return path

    source = workspace.video(video)
    if turns_path is not None:
        if any(x is not None for x in (segmentation_model, embedding_model, num_speakers, threshold)):
            raise ValueError("Retained turns cannot be combined with model settings")
        options = dict(turns_path=local_file(turns_path, ".json"))
    else:
        if not segmentation_model or not embedding_model:
            raise ValueError("Supply turns_path or both local ONNX model files")
        options = dict(segmentation_model=local_file(segmentation_model, ".onnx"),
                       embedding_model=local_file(embedding_model, ".onnx"), num_speakers=num_speakers,
                       threshold=.5 if threshold is None else threshold)
    source_id = fingerprint_source(source)
    with SourceCatalog(workspace.catalog(catalog_path)) as db:
        if not transcript_id or latest_transcript_id(db.connection, source_id) != transcript_id:
            raise ValueError("Missing or changed transcript_id. Refresh find_lines.")
        analysis = get_transcript(db.connection, transcript_id)
    if analysis is None or fingerprint_source(source) != source_id:
        raise ValueError("Source or transcript changed during speaker review")
    run = workspace.create_run("speakers-" + uuid4().hex)
    snapshot = run / "input.json"
    write_json_atomic(snapshot, analysis.model_dump(mode="json"), overwrite=False)
    result = build_speaker_review(source, snapshot, run / "review", **options)
    if fingerprint_source(source) != source_id:
        raise ValueError("Source changed during speaker review")
    return dict(status=result["status"], transcript_id=transcript_id, source_id=source_id,
                speaker_transcript=result["transcript"], review=result["review"],
                turns_path=str(run / "review" / "turns.json"), speakers=result["speakers"],
                segments=result["segments"], evidence="retained" if turns_path is not None else "sherpa_onnx")


def build_speaker_review(
    video,
    transcript_path,
    directory,
    *,
    turns_path=None,
    segmentation_model=None,
    embedding_model=None,
    num_speakers=None,
    threshold=0.5,
    references_path=None,
    context="",
    provider=None,
    response_path=None,
):
    """Create a new review; with no provider/response, publish unknown/reference names only.

    :param turns_path: Retained source-fingerprinted diarization, avoiding another model run.
    :raises ValueError: Existing output, stale source evidence, invalid assignments or identity claims.
    """
    video, transcript_path, directory = (Path(p).resolve() for p in (video, transcript_path, directory))
    if directory.exists() or directory.is_symlink():
        raise ValueError("Use a new output directory; existing reviews are preserved")
    if provider is not None and response_path is not None:
        raise ValueError("Choose a provider or a saved identity response")
    if turns_path is not None and (segmentation_model is not None or embedding_model is not None):
        raise ValueError("Choose retained turns or explicit local ONNX models")
    document = json.loads(transcript_path.read_text(encoding="utf-8"))
    analysis = SpeechAnalysis.model_validate(document)
    if Path(analysis.file_path).resolve() != video:
        raise ValueError("Transcript belongs to another source path")
    source_id = fingerprint_source(video)
    transcript_hash = fingerprint_source(transcript_path)
    previous = (
        validate_attribution(document["speaker_attribution"], analysis, source_id)
        if document.get("speaker_attribution") is not None
        else None
    )
    if turns_path is not None:
        retained = json.loads(Path(turns_path).read_text(encoding="utf-8"))
        if retained["source_id"] != source_id:
            raise ValueError("Retained speaker turns belong to another source")
    else:
        if segmentation_model is None or embedding_model is None:
            raise ValueError("Provide retained turns or both segmentation and embedding model paths")
        retained = dict(
            source_id=source_id,
            **diarize_source(
                video,
                Path(segmentation_model),
                Path(embedding_model),
                num_speakers=num_speakers,
                threshold=threshold,
            ),
        )
        # The last inference frame may slightly exceed the decoded audio boundary.
        for turn in retained["turns"]:
            turn["end"] = min(turn["end"], analysis.duration)
        retained["turns"] = [t for t in retained["turns"] if t["end"] > t["start"]]
    if "decoded_duration" in retained and (
        not math.isfinite(retained["decoded_duration"])
        or abs(retained["decoded_duration"] - analysis.duration) > 0.1
    ):
        raise ValueError("Diarization and transcript use different decoded source durations")
    attribution = attribute_speech(analysis, source_id, retained["turns"], method=retained["method"])
    if previous is not None:
        if previous.turns != attribution.turns:
            raise ValueError(
                "Existing speaker attribution differs; use the original transcript to recluster voices"
            )
        attribution = attribution.model_copy(update={"identities": previous.identities})
    if references_path is not None:
        attribution = bind_references(
            attribution, json.loads(Path(references_path).read_text(encoding="utf-8"))
        )
    request = prepare_identity_request(analysis, attribution, context)
    response = Path(response_path).read_text(encoding="utf-8") if response_path is not None else None
    if provider is not None:
        response = provider.generate(request)
    if response is not None:
        attribution = apply_identity_response(attribution, response)
    validate_attribution(attribution.model_dump(mode="json"), analysis, source_id)
    if fingerprint_source(video) != source_id or fingerprint_source(transcript_path) != transcript_hash:
        raise ValueError("Source or transcript changed during speaker attribution")
    directory.mkdir(parents=True)
    document = dict(
        **analysis.model_dump(mode="json"), speaker_attribution=attribution.model_dump(mode="json")
    )
    write_json_atomic(directory / "transcript.json", document, ensure_ascii=False, overwrite=False)
    write_json_atomic(directory / "turns.json", retained, overwrite=False)
    write_json_atomic(
        directory / "identity-request.json",
        dict(
            system_prompt=request.system_prompt,
            storyboard=request.storyboard,
            response_schema=SpeakerIdentities.model_json_schema(),
        ),
        ensure_ascii=False,
        overwrite=False,
    )
    if response is not None:
        (directory / "identity-response.json").write_text(response, encoding="utf-8")
    names = {i.speaker_id: f"{i.character_name or i.speaker_id} [{i.status}]" for i in attribution.identities}
    rows = []
    for segment, assignment in zip(analysis.segments, attribution.segments):
        labels = ", ".join(names[s] for s in assignment.speaker_ids) or "unknown"
        words = " ".join(
            f"{html.escape(w.word)} ({html.escape(', '.join(names[s] for s in a.speaker_ids) or 'unknown')}; {a.status})"
            for w, a in zip(segment.words, assignment.words)
        )
        rows.append(
            f"<article><small>{segment.start:.2f}–{segment.end:.2f}s · {assignment.status}</small>"
            f"<h2>{html.escape(labels)}</h2><p>{html.escape(segment.text)}</p>"
            f"<details><summary>Word assignments</summary>{words}</details>"
            f'<a href="{html.escape(video.as_uri(), quote=True)}#t={segment.start},{segment.end}">Play source interval</a></article>'
        )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Speaker transcript</title>'
        "<style>body{max-width:950px;margin:40px auto;padding:20px;font:17px system-ui;background:#111827;color:#e5e7eb}"
        "article{padding:16px 0;border-bottom:1px solid #374151}h2{font-size:18px}a{color:#93c5fd}</style>"
        "<h1>Speaker transcript</h1><p>Voice groups are model evidence. Reference names are editor-supplied; "
        "inferred names are unconfirmed hypotheses. Words and timestamps are unchanged.</p>"
        '<p><a href="transcript.json">Annotated transcript</a> · <a href="identity-request.json">Identity request</a></p>'
        + "".join(rows)
        + "</html>"
    )
    (directory / "index.html").write_text(page, encoding="utf-8")
    return dict(
        status="speaker_review_ready",
        transcript=str(directory / "transcript.json"),
        review=str(directory / "index.html"),
        request=str(directory / "identity-request.json"),
        speakers=len(attribution.identities),
        segments=len(attribution.segments),
        identity_model_calls=int(provider is not None),
    )
