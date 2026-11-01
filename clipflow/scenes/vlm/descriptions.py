"""Conservative visual descriptions generated through existing provider adapters."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event
from typing import Any, Optional, Protocol

from pydantic import ValidationError

from clipflow.contracts.inference import ModelRequest, StructuredModel
from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.models import SceneCard, SceneDescription, SceneDescriptionBatch
from clipflow.scenes.settings import SCENE_CARD_JPEG_QUALITY
from clipflow.scenes.vlm.prompts import DESCRIPTION_PROMPT
from clipflow.tracing import annotate_trace, span, submit_with_trace

logger = logging.getLogger(__name__)


def _description_metadata(
    candidates: list[CandidateSegment],
    ordered_cards: list[SceneCard],
    sample_times: Optional[list[list[float]]],
) -> list[dict[str, Any]]:
    """Describe sampled evidence in candidate order for prompts and cache keys.

    :param candidates: Aligned candidate segments.
    :param ordered_cards: Cards sorted by candidate index.
    :param sample_times: Optional timestamps in seconds per candidate.
    :returns: Metadata dictionary for each candidate.
    """
    return [
        {
            "scene_id": card.candidate_index,
            "duration": round(candidates[card.candidate_index].duration, 3),
            "card_layout": (
                "Chronological grid: left to right, then top to bottom. "
                "Labels are source timestamps in seconds. Ignore blank padding."
                if sample_times is not None
                else "Left=start, center=peak motion or midpoint, right=end."
            ),
            "sample_times": sample_times[card.candidate_index] if sample_times is not None else None,
        }
        for card in ordered_cards
    ]


def _description_cache_key(
    provider: StructuredModel,
    candidate: CandidateSegment,
    card: SceneCard,
    metadata: dict[str, Any],
) -> str:
    """Identify visual evidence independently of its current candidate index."""
    identity = {
        "format": 1,
        "provider": provider.name,
        "model": provider.model,
        "prompt": DESCRIPTION_PROMPT,
        "schema": SceneDescriptionBatch.model_json_schema(),
        "image": hashlib.sha256(card.image_bytes).hexdigest(),
        "mime_type": card.mime_type,
        "source_range": [candidate.source_start, candidate.source_end],
        "metadata": {k: v for k, v in metadata.items() if k != "scene_id"},
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def _parse_descriptions(response: str, expected_ids: set[int]) -> list[SceneDescription]:
    """Validate both the response schema and exact scene coverage before publication.

    :param response: Raw JSON response string from model provider.
    :param expected_ids: Set of expected scene IDs.
    :returns: Validated scene descriptions.
    :raises ValueError: If scene IDs are missing, duplicated, or unknown.
    """
    result = SceneDescriptionBatch.model_validate_json(response)
    returned = [item.scene_id for item in result.descriptions]
    if len(returned) != len(expected_ids) or set(returned) != expected_ids:
        raise ValueError("Description response has missing, duplicate or unknown scene IDs.")
    return result.descriptions


def validate_description_workers(workers: Optional[int]) -> None:
    """Reject description limits other than automatic selection or a positive integer.

    :param workers: Worker count or None for automatic sizing.
    :raises ValueError: If workers is not a positive integer or None.
    """
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, int) or workers < 1):
        raise ValueError("description_workers must be a positive integer or None (auto)")


class DescriptionCache(Protocol):
    """Cache boundary for descriptions, independent of decoding and providers."""

    def read_description(self, key: str) -> Optional[dict]:
        """Read a cached observation without the transient scene index."""
        ...

    def write_description(self, key: str, value: dict) -> None:
        """Persist a validated scene observation."""
        ...


class SceneDescriber:
    """Describe small batches with bounded retries supplied by the provider."""

    def __init__(
        self,
        provider: StructuredModel,
        batch_size: int = 5,
        cache: Optional[DescriptionCache] = None,
        refresh: bool = False,
        *,
        workers: Optional[int] = None,
    ) -> None:
        if not 1 <= batch_size <= 10:
            raise ValueError("Description batch size must be between 1 and 10.")
        validate_description_workers(workers)
        self.provider = provider
        self.batch_size = batch_size
        self.cache = cache
        self.refresh = refresh
        self.workers = workers

    def describe(
        self,
        candidates: list[CandidateSegment],
        cards: list[SceneCard],
        sample_times: Optional[list[list[float]]] = None,
    ) -> list[SceneDescription]:
        """Describe candidates using aligned scene cards and optional cached evidence.

        :param cards: Exactly one card per zero-based candidate index.
        :param sample_times: Optional video-relative seconds per candidate, aligned with candidates.
        :returns: Descriptions in candidate order.
        :raises ValueError: If cards, timestamps, or response scene IDs do not match candidates.
        """
        expected = set(range(len(candidates)))
        if len(cards) != len(candidates) or {c.candidate_index for c in cards} != expected:
            raise ValueError("Provide one scene card per candidate, with matching indices.")
        if sample_times is not None and len(sample_times) != len(candidates):
            raise ValueError("Provide sample timestamps for every candidate.")
        ordered_cards = sorted(cards, key=lambda card: card.candidate_index)
        metadata = _description_metadata(candidates, ordered_cards, sample_times)
        keys = {}
        descriptions = {}
        pending = []
        for card in ordered_cards:
            index = card.candidate_index
            candidate = candidates[index]
            keys[index] = _description_cache_key(self.provider, candidate, card, metadata[index])
            cached = self.cache.read_description(keys[index]) if self.cache and not self.refresh else None
            if cached is not None:
                try:
                    descriptions[index] = SceneDescription.model_validate({**cached, "scene_id": index})
                except ValidationError:
                    pass
            if index not in descriptions:
                pending.append(card)
        logger.info("Description cache: %d hits, %d misses", len(descriptions), len(pending))
        with span("scene_descriptions.cache"):
            annotate_trace(hits=len(descriptions), misses=len(pending), refresh=self.refresh)
        batches = [
            pending[start : start + self.batch_size] for start in range(0, len(pending), self.batch_size)
        ]
        capable = getattr(self.provider, "supports_concurrent_requests", False) is True
        worker_count = min(len(batches), self.workers or 4) if capable else 1
        worker_count = max(1, worker_count)
        with span("scene_descriptions.scheduling"):
            annotate_trace(
                requested_workers=self.workers,
                resolved_workers=worker_count,
                concurrent_provider=capable,
                batches=len(batches),
            )
        stopped = Event()

        def describe_batch(batch):
            ids = {card.candidate_index for card in batch}
            request = ModelRequest(
                system_prompt=DESCRIPTION_PROMPT,
                storyboard={"scenes": [metadata[card.candidate_index] for card in batch]},
                scene_cards=batch,
                response_schema=SceneDescriptionBatch,
            )
            with span("scene_descriptions.batch"):
                annotate_trace(provider=self.provider.name, model=self.provider.model, scenes=len(batch))
                try:
                    return _parse_descriptions(self.provider.generate(request), ids)
                except BaseException:
                    stopped.set()
                    raise

        with ExitStack() as workers:
            executor = (
                workers.enter_context(
                    ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="clipflow-describe")
                )
                if worker_count > 1
                else None
            )
            futures = {}
            try:
                if executor is not None:
                    for index in range(worker_count):
                        futures[index] = submit_with_trace(executor, describe_batch, batches[index])
                for index, batch in enumerate(batches):
                    result = futures.pop(index).result() if executor is not None else describe_batch(batch)
                    for item in result:
                        descriptions[item.scene_id] = item
                        if self.cache:
                            self.cache.write_description(
                                keys[item.scene_id], item.model_dump(exclude={"scene_id"})
                            )
                    next_index = index + worker_count
                    if executor is not None and next_index < len(batches) and not stopped.is_set():
                        futures[next_index] = submit_with_trace(executor, describe_batch, batches[next_index])
            finally:
                stopped.set()
                for future in futures.values():
                    future.cancel()
        return [descriptions[index] for index in range(len(candidates))]


def prepare_description_batch(
    candidates: list[CandidateSegment],
    cards: list[SceneCard],
    sample_times: list[list[float]],
) -> ModelRequest:
    """Prepare one complete local batch using the existing description contract.

    :param candidates: Target candidate segments.
    :param cards: Aligned scene cards.
    :param sample_times: Ordered source timestamps per candidate.
    :returns: Prepared inference model request.
    :raises ValueError: If inputs are misaligned or timestamps are invalid.
    """
    if (
        not candidates
        or len(cards) != len(candidates)
        or sorted(card.candidate_index for card in cards) != list(range(len(candidates)))
        or len(sample_times) != len(candidates)
    ):
        raise ValueError("Description batch needs aligned candidates, cards and source timestamps")
    for candidate, times in zip(candidates, sample_times):
        if not isinstance(times, (list, tuple)) or not times:
            raise ValueError("Description evidence needs nonempty source timestamps")
        previous = None
        for time in times:
            if (
                type(time) not in (int, float)
                or not math.isfinite(time)
                or not candidate.source_start - 1e-6 <= time < candidate.source_end
                or previous is not None
                and time <= previous
            ):
                raise ValueError("Description timestamps must be ordered within their source candidate")
            previous = time
    if any(
        not isinstance(c.image_bytes, bytes) or not c.image_bytes or c.mime_type != "image/jpeg"
        for c in cards
    ):
        raise ValueError("Description cards must contain sampled JPEG bytes")
    return ModelRequest(
        system_prompt=DESCRIPTION_PROMPT,
        storyboard={
            "scenes": _description_metadata(
                candidates, sorted(cards, key=lambda c: c.candidate_index), sample_times
            )
        },
        scene_cards=cards,
        response_schema=SceneDescriptionBatch,
    )


def parse_description_batch(raw: str, expected_ids: set[int]) -> list[SceneDescription]:
    """Validate exact scene coverage, including saved responses from earlier batches."""
    return _parse_descriptions(raw, set(expected_ids))


def source_description_recipe(
    provider: StructuredModel,
    max_frames: int = 12,
) -> dict[str, Any]:
    """Identify provider, prompt, schema and sampling independently of batch-local IDs.

    :param provider: Model provider contract.
    :param max_frames: Frame limit per scene card (3 to 24).
    :returns: Recipe dictionary identifying visual description settings.
    :raises ValueError: If max_frames is outside 3 to 24.
    """
    if type(max_frames) is not int or not 3 <= max_frames <= 24:
        raise ValueError("Frame limit must be between 3 and 24")
    return {
        "version": "catalog-descriptions-v1",
        "provider": provider.name,
        "model": provider.model,
        "prompt": DESCRIPTION_PROMPT,
        "schema": SceneDescriptionBatch.model_json_schema(),
        "sampling": "chronological-2fps-deduplicated-v1",
        "max_frames": max_frames,
        "jpeg_quality": SCENE_CARD_JPEG_QUALITY,
    }
