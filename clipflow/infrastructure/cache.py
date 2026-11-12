"""Compatible cache facade forwarding scene and speech work to their features."""

import logging
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional

from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue import cache as speech_cache
from clipflow.infrastructure.cache_store import DiskCacheStore
from clipflow.infrastructure.source_identity import _digest, _source_signature
from clipflow.scenes import cache as scene_cache
from clipflow.scenes import compute_visual_focus_features, create_scene_cards
from clipflow.scenes.models import SceneCard
from clipflow.scenes.refinement.shot_bounds import scene_anchor_times
from clipflow.scenes.settings import (
    SCENE_CARD_HEIGHT,
    SCENE_CARD_JPEG_QUALITY,
    SCENE_CARD_WIDTH,
    visual_focus_settings,
)
from clipflow.tracing import annotate_trace, traced

logger = logging.getLogger(__name__)
_CACHE_FORMAT = 1
# Bump these when extraction or card sampling/encoding behavior changes.
_ANALYZER_VERSION = 3
_CARD_VERSION = 1


def source_signature(path: Path) -> str:
    """Fingerprint path, metadata and bounded file samples for cache identity."""
    return _source_signature(path)


def _extract_windowed_candidates(
    path: str, asset_id: str, target_segment_dur: Optional[float] = None, *, proxy_dir: Path
) -> List[CandidateSegment]:
    """Cut a source with the parallel window detector; long-shot splitting is no longer supported."""
    if target_segment_dur is not None:
        raise ValueError("Splitting long shots by target duration is not supported by window indexing")
    from clipflow.scenes.adapters.analysis import extract_video_metadata
    from clipflow.scenes.adapters.windows import analyze_source_any_rate

    metadata = {"duration_seconds": extract_video_metadata(path).duration}
    return analyze_source_any_rate(path, asset_id, metadata, proxy_dir).candidates

class VideoAnalysisCache(DiskCacheStore):
    """Keep source-derived metadata and JPEG cards within one shared LRU budget."""

    @traced("cache.visual_focus")
    def _focus_for_group(self, candidates: List[CandidateSegment]) -> List[tuple[float, bool]]:
        """Cache complete focus evidence for one ordered source group."""
        source = Path(candidates[0].file_path).resolve()
        annotate_trace(source=source.name, candidate_count=len(candidates))
        try:
            signature = _source_signature(source)
        except OSError as error:
            logger.warning("Could not fingerprint visual focus source: %s", error)
            annotate_trace(cache_hit=False, cacheable=False)
            return compute_visual_focus_features(candidates)
        key = _digest(
            {
                "format": _CACHE_FORMAT,
                "source": signature,
                "settings": visual_focus_settings(),
                "scenes": [
                    (
                        candidate.source_start,
                        candidate.source_end,
                        candidate.peak_motion_time,
                        scene_anchor_times(candidate),
                    )
                    for candidate in candidates
                ],
            }
        )
        return scene_cache.focus_features_for(
            self,
            self._path("focus", key, "json"),
            candidates,
            compute_visual_focus_features,
            annotate_trace,
            logger,
        )

    def focus_for(self, candidates: List[CandidateSegment]) -> List[tuple[float, bool]]:
        """Reuse source focus scores and restore the caller's candidate order."""
        groups: dict[str, list[tuple[int, CandidateSegment]]] = {}
        for index, candidate in enumerate(candidates):
            groups.setdefault(candidate.file_path, []).append((index, candidate))
        features = [(0.5, False)] * len(candidates)
        for indexed in groups.values():
            scores = self._focus_for_group([candidate for _, candidate in indexed])
            for (index, _), score in zip(indexed, scores):
                features[index] = score
        return features

    @traced("cache.speech_analysis")
    def speech_for(
        self,
        video_path: Path,
        settings: dict,
        transcribe: Callable[[], Optional[SpeechAnalysis]],
    ) -> Optional[SpeechAnalysis]:
        """Reuse complete transcripts, rewriting temporary audio paths to the source.

        :param transcribe: Called only on a cache miss; recognition errors propagate.
        :returns: Transcript, or ``None`` when the callback reports unreadable audio.
        """
        source = Path(video_path).resolve()
        key = _digest(
            {
                "format": _CACHE_FORMAT,
                "source": _source_signature(source),
                "settings": settings,
                "schema": SpeechAnalysis.model_json_schema(),
            }
        )
        entry = self._path("speech", key, "json")
        return speech_cache.speech_for(
            self,
            entry,
            source,
            settings,
            transcribe,
            annotate_trace,
            logger,
        )

    def read_description(self, key: str) -> Optional[dict]:
        """Read a description payload; corrupt entries behave as cache misses."""
        return scene_cache.read_description(self, key)

    def write_description(self, key: str, payload: dict) -> None:
        """Cache the caller's description payload; log publication I/O failures."""
        scene_cache.write_description(self, key, payload, logger)

    def _candidate_entry(self, source_path: Path, target_segment_dur: Optional[float]) -> Path:
        """Key candidate analysis by source fingerprint, settings and analyzer version."""
        key = _digest(
            {
                "format": _CACHE_FORMAT,
                "source": _source_signature(source_path),
                "analyzer": _ANALYZER_VERSION,
                "target_segment_dur": target_segment_dur,
            }
        )
        return self._path("candidates", key, "json")

    def _read_candidates(
        self, entry: Path, source_path: Path, asset_id: str
    ) -> Optional[List[CandidateSegment]]:
        """Read candidates and remap source identity; invalid entries are misses."""
        return scene_cache.read_candidates(entry, source_path, asset_id)

    def peek_candidates_for(
        self,
        video_path: Path,
        asset_id: str,
        target_segment_dur: Optional[float] = None,
    ) -> Optional[List[CandidateSegment]]:
        """Read cached candidates without touching LRU state or analyzing video."""
        source_path = Path(video_path).resolve()
        return self._read_candidates(
            self._candidate_entry(source_path, target_segment_dur), source_path, asset_id
        )

    @traced("cache.video_analysis")
    def candidates_for(
        self,
        video_path: Path,
        asset_id: str,
        target_segment_dur: Optional[float] = None,
    ) -> List[CandidateSegment]:
        """Reuse source analysis or extract candidates, logging cache-write failures.

        :param asset_id: Current source ID applied to fresh and cached candidates.
        :returns: Candidates with original-video-axis source intervals.
        """
        source_path = Path(video_path).resolve()
        entry = self._candidate_entry(source_path, target_segment_dur)
        return scene_cache.candidates_for(
            self,
            entry,
            source_path,
            asset_id,
            target_segment_dur,
            # Proxies for variable-frame-rate sources stay inside this cache, never beside user media.
            partial(_extract_windowed_candidates, proxy_dir=self.directory / "proxies"),
            annotate_trace,
            logger,
        )

    @traced("cache.scene_cards")
    def _cards_for_group(self, candidates: List[CandidateSegment]) -> List[bytes]:
        """Reuse or encode JPEG evidence for one source group.

        :param candidates: Nonempty group in requested sampling order.
        :returns: Image bytes aligned with group order, without global scene indices.
        """
        source_path = Path(candidates[0].file_path).resolve()
        annotate_trace(source=source_path.name, card_count=len(candidates))
        key = _digest(
            {
                "format": _CACHE_FORMAT,
                "source": _source_signature(source_path),
                "cards": _CARD_VERSION,
                "width": SCENE_CARD_WIDTH,
                "height": SCENE_CARD_HEIGHT,
                "jpeg_quality": SCENE_CARD_JPEG_QUALITY,
                "samples": [
                    (candidate.source_start, candidate.source_end, candidate.peak_motion_time)
                    for candidate in candidates
                ],
            }
        )
        entry = self._path("cards", key, "zip")
        return scene_cache.card_images_for(
            self,
            entry,
            source_path,
            candidates,
            create_scene_cards,
            SCENE_CARD_WIDTH,
            SCENE_CARD_HEIGHT,
            SCENE_CARD_JPEG_QUALITY,
            annotate_trace,
            logger,
        )

    def cards_for(self, candidates: List[CandidateSegment]) -> List[SceneCard]:
        """Cache per-source cards and return them with global candidate indices."""
        groups: dict[tuple[str, str], list[tuple[int, CandidateSegment]]] = {}
        for index, candidate in enumerate(candidates):
            groups.setdefault((candidate.file_path, candidate.asset_id), []).append((index, candidate))

        cards: list[Optional[SceneCard]] = [None] * len(candidates)
        for indexed_candidates in groups.values():
            images = self._cards_for_group([candidate for _, candidate in indexed_candidates])
            for (global_index, _), image in zip(indexed_candidates, images):
                cards[global_index] = SceneCard(global_index, image, "image/jpeg")
        return [card for card in cards if card is not None]
