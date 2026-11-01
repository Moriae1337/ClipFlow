"""Prepare evidence-backed dialogue requests without dispatching inference."""

import json
import math
from copy import deepcopy
from typing import Optional

from clipflow.contracts.inference import ModelRequest
from clipflow.dialogue.models import RetrievedMomentSelection
from clipflow.dialogue.retrieval.evidence import build_evidence_pack
from clipflow.dialogue.retrieval.prompts import MUSIC_CONTEXT_PROMPT, RETRIEVED_MOMENT_PROMPT


def prepare_retrieval_request(
    windows: list[dict],
    brief: str,
    *,
    target_duration_seconds: float,
    voice_budget_seconds: float,
    music_context: Optional[dict] = None,
) -> Optional[ModelRequest]:
    """Prepare one request, or return None when no evidence window fits.

    :param windows: Prepared context windows in relevance order.
    :param voice_budget_seconds: Maximum duration of each alternative excerpt.
    """
    validate_retrieval_constraints(brief, target_duration_seconds, voice_budget_seconds)

    evidence = build_evidence_pack(windows)
    if not evidence["windows"]:
        return None

    payload = {
        "version": 1,
        "brief": brief,
        "target_duration_seconds": target_duration_seconds,
        "voice_budget_seconds": voice_budget_seconds,
        "evidence": evidence,
    }
    if music_context is not None:
        encoded = json.dumps(music_context, ensure_ascii=False, allow_nan=False)
        if len(encoded) > 4000:
            raise ValueError("Music context exceeds request budget")
        payload.update(version=2, music_context=deepcopy(music_context))
    return ModelRequest(
        system_prompt=RETRIEVED_MOMENT_PROMPT + (MUSIC_CONTEXT_PROMPT if music_context is not None else ""),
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

    if voice_budget_seconds > target_duration_seconds:
        raise ValueError("Voice budget cannot exceed target duration")
