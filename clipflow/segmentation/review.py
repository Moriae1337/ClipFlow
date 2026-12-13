"""Rank short-lived coverage changes and build compact review images."""

from collections import deque

import cv2
import numpy as np


def select_frames(samples, count: int, *, comparison=None) -> list[int]:
    """Return ordered relative indices. Scores flag change, not necessarily a defect."""
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("Choose 1 to 8 frames.")
    recent = deque(maxlen=3)
    scores = []
    pairs = zip(samples, comparison) if comparison is not None else ((m, None) for m in samples)
    for mask, prior in pairs:
        small = cv2.resize(mask, (160, 90), interpolation=cv2.INTER_AREA)
        active = small >= 128
        area = int(active.sum())
        score = float(area == 0)
        if prior is not None:
            old = cv2.resize(prior, (160, 90), interpolation=cv2.INTER_AREA)
            score += float(cv2.absdiff(small, old).sum()) / max(1, int(old.sum()), int(small.sum()))
        scores.append(score)
        recent.append((active, area))
        if len(recent) == 3:
            (a, left), (b, center), (c, right) = recent
            expected = (left + right) / 2
            flips = np.count_nonzero((a == c) & (a != b))
            # A dropout should not promote its two otherwise normal neighbors.
            excursion = max(0, min(left, right) - center, center - max(left, right))
            scores[-2] += (flips + excursion) / max(1, expected)
            # A detached speck can be tiny relative to the main moving silhouette.
            if np.any(b & ~(a | c)):
                _, labels, stats, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
                overlap = np.bincount(labels.ravel(), weights=(a | c).ravel(), minlength=len(stats))
                detached = (overlap[1:] == 0) & (stats[1:, cv2.CC_STAT_AREA] >= 4)
                if np.any(detached):
                    scores[-2] += 0.25
    n = len(scores)
    if not n:
        raise ValueError("Empty mask sequence.")
    if count == 1:
        return [max(range(n), key=lambda k: (scores[k], -abs(k - n // 2)))]
    picks = {0, n - 1}
    if count >= 4:
        picks.add(n // 2)
    for i in sorted(range(n), key=scores.__getitem__, reverse=True):
        if len(picks) >= count or scores[i] == 0:
            break
        picks.add(i)
    while len(picks) < min(count, n):
        picks.add(max(range(n), key=lambda i: min(abs(i - j) for j in picks)))
    return sorted(picks)


def _label(tile, text):
    bar = np.full((24, tile.shape[1], 3), (38, 28, 21), np.uint8)
    cv2.putText(bar, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (242, 235, 219), 1, cv2.LINE_AA)
    return np.vstack((bar, tile))


def _tint(image, mask):
    weight = mask[..., None].astype(np.float32) / 510
    return (image * (1 - weight) + weight * np.array([240, 200, 12], np.float32)).astype(np.uint8)


def review_column(image, mask, frame, version, before=None, previous=None):
    """Return a labeled BGR column and exact full-resolution change counts."""
    h, w = mask.shape
    if image.shape[:2] != (h, w):
        raise ValueError("Mask and source geometry differ.")
    scale = min(320 / w, 240 / h)
    dims = max(1, round(w * scale)), max(1, round(h * scale))

    def tile(pixels):
        small = cv2.resize(pixels, dims, interpolation=cv2.INTER_AREA)
        result = np.zeros((dims[1], 320, 3), np.uint8)
        x = (320 - dims[0]) // 2
        result[:, x : x + dims[0]] = small
        return result

    rgb = tile(image)
    alpha = tile(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    current = _label(_tint(rgb, alpha[..., 0]), f"#{frame}   v{version}")
    stats = {"frame": frame, "coverage": round(float(mask.mean()) / 255, 6)}
    if before is None:
        return np.vstack((current, _label(alpha, "Coverage"))), stats
    prior = tile(cv2.cvtColor(before, cv2.COLOR_GRAY2BGR))[..., 0]
    old = _label(_tint(rgb, prior), f"#{frame}   v{previous}  before")
    lost = cv2.subtract(before, mask)
    added = cv2.subtract(mask, before)
    stats.update(lost_px=int(np.count_nonzero(lost)), added_px=int(np.count_nonzero(added)))
    delta = tile(cv2.merge((np.zeros_like(added), added, lost)))
    return np.vstack((old, current, _label(delta, "Red: lost    Green: added"))), stats
