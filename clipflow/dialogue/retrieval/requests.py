"""Prepare evidence-backed dialogue requests without dispatching inference."""

import json
import math
from copy import deepcopy
from typing import Any, Mapping, Optional

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.constants import VOICE_BUDGET_TOLERANCE_SECONDS
from clipflow.dialogue.models import RetrievedMomentSelection
from clipflow.dialogue.preparation.phrases import segment_word_subunits
from clipflow.dialogue.retrieval.evidence import build_evidence_pack
from clipflow.dialogue.retrieval.prompts import (
    MUSIC_CONTEXT_PROMPT,
    RETRIEVED_MOMENT_PROMPT,
    SUBUNIT_RETRIEVAL_PROMPT,
)
from clipflow.dialogue.speakers import SPEAKER_CONTEXT_PROMPT, SpeakerAttribution, _context_from_validated

MAX_RETRIEVAL_PAYLOAD_CHARS = 64_000


def _speaker_rows(
    analysis: SpeechAnalysis, attribution: SpeakerAttribution, indexes: list[int]
) -> list[dict[str, Any]]:
    """Compact voice evidence; word assignments only where the voice changes."""
    rows = []
    for row in _context_from_validated(analysis, attribution, indexes)["segments"]:
        compact = {k: row[k] for k in ("segment_index", "speaker_ids", "status", "coverage")}
        if row["status"] in ("mixed", "overlap"):
            compact["words"] = [
                {k: w[k] for k in ("word_index", "word", "speaker_ids", "status")} for w in row["words"]
            ]
        rows.append(compact)
    return rows


def _collect_speakers(
    windows: list[dict],
    transcripts: Optional[Mapping[str, tuple[str, SpeechAnalysis]]],
    speaker_attributions: Optional[Mapping[str, SpeakerAttribution]],
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Project validated voice evidence onto evidence segments, omitting it explicitly over budget."""
    if not speaker_attributions or transcripts is None:
        return []
    indexes: dict[str, list[int]] = {}
    for window in windows:
        tid = window["transcript_id"]
        if tid in speaker_attributions and tid in transcripts:
            indexes.setdefault(tid, []).extend(row["segment_index"] for row in window["segments"])
    contexts: list[dict[str, Any]] = []
    for tid, selected in indexes.items():
        attribution = speaker_attributions[tid]
        contexts.append(
            {
                "transcript_id": tid,
                "identities": [i.model_dump(mode="json") for i in attribution.identities],
                "segments": _speaker_rows(transcripts[tid][1], attribution, sorted(set(selected))),
            }
        )
    encoded = json.dumps({**payload, "speaker_attribution": contexts}, ensure_ascii=False, allow_nan=False)
    if len(encoded) > MAX_RETRIEVAL_PAYLOAD_CHARS:
        # Explicit, not silent: the model sees that voice evidence was omitted.
        contexts = [{**c, "segments": [], "omitted_segments": len(c["segments"])} for c in contexts]
    return contexts


def _collect_subunits(
    windows: list[dict],
    transcripts: Optional[Mapping[str, tuple[str, SpeechAnalysis]]],
    voice_budget_seconds: float,
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect bounded pre-split word units for segments already present in windows."""
    if transcripts is None:
        return []
    subunits: list[dict[str, Any]] = []
    for window in windows:
        transcript_id = window["transcript_id"]
        record = transcripts.get(transcript_id)
        if record is None:
            continue
        _, analysis = record
        for row in window["segments"]:
            units = segment_word_subunits(
                analysis, row["segment_index"], max_duration=voice_budget_seconds
            )
            if not units:
                continue
            entry = {
                "transcript_id": transcript_id,
                "segment_index": row["segment_index"],
                "units": units,
            }
            candidate = [*subunits, entry]
            encoded = json.dumps(
                {**payload, "segment_subunits": candidate}, ensure_ascii=False, allow_nan=False
            )
            if len(encoded) > MAX_RETRIEVAL_PAYLOAD_CHARS:
                return subunits
            subunits = candidate
    return subunits


def prepare_retrieval_request(
    windows: list[dict],
    brief: str,
    *,
    target_duration_seconds: float,
    voice_budget_seconds: float,
    music_context: Optional[dict] = None,
    transcripts: Optional[Mapping[str, tuple[str, SpeechAnalysis]]] = None,
    speaker_attributions: Optional[Mapping[str, SpeakerAttribution]] = None,
    max_windows: int = 8,
) -> Optional[ModelRequest]:
    """Prepare one request, or return None when no evidence window fits.

    :param windows: Prepared context windows in relevance order.
    :param max_windows: Window cap; the character budget still applies.
    :param voice_budget_seconds: Maximum duration of each alternative excerpt.
    :param speaker_attributions: Validated voice evidence by transcript id; requires ``transcripts``.
    """
    validate_retrieval_constraints(brief, target_duration_seconds, voice_budget_seconds)

    evidence = build_evidence_pack(windows, max_windows=max_windows)
    if not evidence["windows"]:
        return None

    payload: dict[str, Any] = {
        "version": 1,
        "brief": brief,
        "target_duration_seconds": target_duration_seconds,
        "voice_budget_seconds": voice_budget_seconds,
        "evidence": evidence,
    }
    prompt = RETRIEVED_MOMENT_PROMPT
    if music_context is not None:
        encoded = json.dumps(music_context, ensure_ascii=False, allow_nan=False)
        if len(encoded) > 4000:
            raise ValueError("Music context exceeds request budget")
        payload.update(version=2, music_context=deepcopy(music_context))
        prompt += MUSIC_CONTEXT_PROMPT
    speakers = _collect_speakers(evidence["windows"], transcripts, speaker_attributions, payload)
    if speakers:
        payload["speaker_attribution"] = speakers
        prompt += SPEAKER_CONTEXT_PROMPT
    subunits = _collect_subunits(evidence["windows"], transcripts, voice_budget_seconds, payload)
    if subunits:
        payload["segment_subunits"] = subunits
        prompt += SUBUNIT_RETRIEVAL_PROMPT
    return ModelRequest(
        system_prompt=prompt,
        storyboard=payload,
        scene_cards=[],
        response_schema=RetrievedMomentSelection,
    )


def validate_retrieval_constraints(
    brief: str, target_duration_seconds: float, voice_budget_seconds: float
) -> None:
    """Reject invalid briefs and budgets before storage or provider work."""
    if not isinstance(brief, str) or not brief.strip() or len(brief) > 2_000:
        raise ValueError("Brief must contain 1–2000 characters")

    for value in (target_duration_seconds, voice_budget_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Durations must be finite positive numbers")

    if voice_budget_seconds > target_duration_seconds + VOICE_BUDGET_TOLERANCE_SECONDS:
        raise ValueError("Voice budget cannot exceed target duration")
