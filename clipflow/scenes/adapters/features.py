"""Visual feature extraction from decoded video frames: saliency, focus, and color."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.adapters.analysis import release_capture
from clipflow.scenes.adapters.cards import sample_scene_times
from clipflow.scenes.settings import FALLBACK_FPS, FRAME_SIZE
from clipflow.tracing import annotate_trace, traced

logger = logging.getLogger(__name__)


# --- Color Histogram Features ---


def extract_hsv_histogram(frame: np.ndarray) -> np.ndarray:
    """Extract a normalized, flattened HSV histogram.

    :param frame: BGR color frame.
    :returns: Histogram with 512 bins.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def calculate_color_similarity(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """Compare HSV histograms using Bhattacharyya distance.

    :param hist1: First normalized HSV histogram.
    :param hist2: Second normalized HSV histogram.
    :returns: Similarity between 0 and 1, with 1 indicating identical histograms.
    """
    dist = float(
        cv2.compareHist(hist1.astype(np.float32), hist2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)
    )
    return min(1.0, max(0.0, 1.0 - dist))


def compute_segment_color_features(file_path: str, candidates: list[CandidateSegment]) -> list[np.ndarray]:
    """Extract each candidate midpoint HSV histogram.

    :param file_path: Path to video media file.
    :param candidates: Candidate segments to extract features for.
    :returns: Histograms in candidate order; 512 zero bins for unreadable frames.
    """
    cap = cv2.VideoCapture(file_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        features: list[np.ndarray] = []
        for cand in candidates:
            mid_time = (cand.source_start + cand.source_end) / 2.0
            mid_frame = int(mid_time * fps)

            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
            ret, frame = cap.read()
            if ret and frame is not None:
                small_frame = cv2.resize(frame, (160, 120))
                hist = extract_hsv_histogram(small_frame)
            else:
                hist = np.zeros(512, dtype=np.float32)

            features.append(hist)
    finally:
        release_capture(cap)
    return features


# --- Saliency and Abstract Texture Features ---


def calculate_visual_saliency(frame: np.ndarray) -> float:
    """Estimate subject saliency from detail and contrast.

    :param frame: BGR color frame.
    :returns: Heuristic score between 0 and 1.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.35), int(h * 0.35)), 0, 0, 360, 1.0, -1)

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    center_detail = float(np.mean(grad_mag * mask))
    overall_detail = float(np.mean(grad_mag)) + 1e-5

    center_focus_ratio = min(2.0, center_detail / overall_detail)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    contrast_std = float(np.std(hsv[:, :, 2])) + float(np.std(hsv[:, :, 1]))

    saliency = (0.6 * min(1.0, center_detail / 80.0) * center_focus_ratio) + (
        0.4 * min(1.0, contrast_std / 70.0)
    )
    return min(1.0, max(0.0, float(saliency)))


def is_abstract_texture(frame: np.ndarray) -> bool:
    """Flag frames with uniform texture or little focused detail.

    :param frame: BGR color frame.
    :returns: True if frame appears abstract or uniform.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    val_std = float(np.std(hsv[:, :, 2]))
    sat_mean = float(np.mean(hsv[:, :, 1]))

    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150)

    center_edges = np.mean(edges[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4])
    total_edges = np.mean(edges) + 1e-5

    is_uniform_texture = val_std < 25.0 and sat_mean < 40.0
    lacks_focused_subject = center_edges / total_edges < 0.6 and total_edges < 10.0

    return is_uniform_texture or lacks_focused_subject


def compute_auto_ai_scores(
    file_path: str,
    candidates: list[CandidateSegment],
    *,
    decode_status: Optional[list[bool]] = None,
) -> list[tuple[float, bool]]:
    """Score each candidate start, peak, and end sample.

    :param file_path: Path to video media file.
    :param candidates: Candidate segments to score.
    :param decode_status: Optional output list appended with whether all three samples decoded per candidate.
    :returns: Saliency and abstract flags in candidate order; unreadable candidates use ``(0.5, False)``.
    """
    cap = cv2.VideoCapture(file_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = FALLBACK_FPS

        results: list[tuple[float, bool]] = []
        for cand in candidates:
            saliency_scores = []
            abstract_flags = []
            complete = True
            for timestamp in sample_scene_times(cand):
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp * fps)):
                    complete = False
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue
                small_frame = cv2.resize(frame, FRAME_SIZE)
                saliency_scores.append(calculate_visual_saliency(small_frame))
                abstract_flags.append(is_abstract_texture(small_frame))

            if decode_status is not None:
                decode_status.append(complete and len(saliency_scores) == 3)
            if saliency_scores:
                results.append(
                    (
                        float(np.mean(saliency_scores)),
                        sum(abstract_flags) > len(abstract_flags) / 2,
                    )
                )
            else:
                results.append((0.5, False))
    finally:
        release_capture(cap)
    return results


# --- Visual Focus Grouped Calculation ---


@traced("video.visual_focus_features")
def compute_visual_focus_features(
    candidates: list[CandidateSegment],
    *,
    decode_status: Optional[list[bool]] = None,
) -> list[tuple[float, bool]]:
    """Compute lightweight subject-focus and abstract-frame hints per candidate.

    :param candidates: Candidate segments to score.
    :param decode_status: Optional output list appended with complete-decoding flags in candidate order.
    :returns: List of (saliency_score, is_abstract) pairs in candidate order.
    """
    results: list[Optional[tuple[float, bool]]] = [None] * len(candidates)
    complete = [False] * len(candidates)
    groups: dict[str, list[tuple[int, CandidateSegment]]] = {}
    for index, candidate in enumerate(candidates):
        groups.setdefault(candidate.file_path, []).append((index, candidate))

    for file_path, indexed_candidates in groups.items():
        try:
            statuses: list[bool] = []
            features = compute_auto_ai_scores(
                file_path,
                [candidate for _, candidate in indexed_candidates],
                **({"decode_status": statuses} if decode_status is not None else {}),
            )
            for position, ((index, _), feature) in enumerate(zip(indexed_candidates, features)):
                results[index] = (float(feature[0]), bool(feature[1]))
                complete[index] = position < len(statuses) and statuses[position]
        except Exception as error:
            logger.warning("Visual focus scoring failed for '%s': %s", file_path, error)

    annotate_trace(
        candidate_count=len(candidates), fallback_count=sum(feature is None for feature in results)
    )
    if decode_status is not None:
        decode_status.extend(complete)
    return [feature if feature is not None else (0.5, False) for feature in results]
