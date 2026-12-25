"""Scene and description contact-sheet card generation for visual models."""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from typing import Optional

import cv2
import numpy as np

from clipflow.core.contracts.media import CandidateSegment, SceneCard
from clipflow.source.scenes.shot_bounds import (
    SCENE_CARD_HEIGHT,
    SCENE_CARD_JPEG_QUALITY,
    SCENE_CARD_WIDTH,
    inclusive_frame_bounds,
    scene_anchor_times,
)

logger = logging.getLogger(__name__)


def sample_scene_times(candidate: CandidateSegment) -> tuple[float, float, float]:
    """Return start, impact, and end anchors in video-relative seconds.

    Args:
        candidate: Candidate segment with source bounds.

    Returns:
        Three anchor timestamps in seconds.
    """
    return scene_anchor_times(candidate)


def sample_trim_times(candidate: CandidateSegment, fps: float) -> tuple[float, float, float]:
    """Return first, middle, and last frame times in video-relative seconds.

    Args:
        candidate: Candidate segment with source bounds.
        fps: Video frame rate.

    Returns:
        Three frame timestamps in seconds.
    """
    first, last = inclusive_frame_bounds(candidate, fps)
    return first / fps, ((first + last) // 2) / fps, last / fps


def source_rate(file_path: str) -> float:
    """Return the frame rate that numbers this file's frames in `create_timed_frame_sheets`."""
    capture = cv2.VideoCapture(file_path)
    try:
        return capture.get(cv2.CAP_PROP_FPS) or 30.0
    finally:
        capture.release()


def _read_frame(capture: cv2.VideoCapture, timestamp: float, fps: float) -> np.ndarray:
    """Seek to a source frame and decode it.

    Args:
        capture: Open OpenCV video capture object.
        timestamp: Video-relative seconds.
        fps: Video frame rate.

    Returns:
        Decoded BGR image frame.

    Raises:
        ValueError: If the frame cannot be decoded.
    """
    capture.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp * fps))
    ok, frame = capture.read()
    if not ok or frame is None:
        raise ValueError(f"Could not extract frame at {timestamp:.3f}s.")
    return frame


def _make_contact_sheet(
    frames: list[np.ndarray], width: int, height: int, labels: Sequence[str]
) -> np.ndarray:
    """Compose ordered frames into a labelled scene card."""
    panel_width = width // len(frames)
    panels = []
    for frame, label in zip(frames, labels):
        scale = min(panel_width / frame.shape[1], height / frame.shape[0])
        resized = cv2.resize(
            frame,
            (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
        panel = np.zeros((height, panel_width, 3), dtype=np.uint8)
        offset_y = (height - resized.shape[0]) // 2
        offset_x = (panel_width - resized.shape[1]) // 2
        panel[offset_y : offset_y + resized.shape[0], offset_x : offset_x + resized.shape[1]] = resized
        cv2.putText(panel, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(panel)
    return cv2.hconcat(panels)


# Header band height in pixels above each scene in a batch sheet.
SHEET_HEADER_HEIGHT = 44


def _tile_grid(tiles: Sequence[np.ndarray], columns: int) -> np.ndarray:
    """Lay equally wide tiles out in bordered rows, padding short tiles and the last row with black."""
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start:start + columns]
        tallest = max(tile.shape[0] for tile in row)
        row = [cv2.copyMakeBorder(t, 0, tallest - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
               for t in row]
        row += [np.zeros_like(row[0])] * (columns - len(row))
        rows.append(cv2.hconcat([cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(90, 90, 90))
                                 for t in row]))
    return cv2.vconcat(rows)


def compose_batch_sheet(
    cards: Sequence[SceneCard],
) -> bytes:
    """Tile one request's scene cards into a single labelled JPEG.

    For agents that inspect one image per step: tiles keep `scene_id` order and carry large
    `SCENE <scene_id>` headers; shorter tiles in a row are padded with black. The layout is
    2 x 576 px only when every card is a wide strip, otherwise 4 x 288 px.

    Raises:
        ValueError: No cards, an undecodable card or a failed JPEG encode.
    """
    if not cards:
        raise ValueError("A batch sheet needs at least one scene card")
    images = []
    for card in sorted(cards, key=lambda c: c.candidate_index):
        image = cv2.imdecode(np.frombuffer(card.image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Scene card {card.candidate_index} is not a decodable image")
        images.append((card, image))
    # One taller card would be stretched to 576 px wide, so only all-strip requests go wide.
    wide = all(image.shape[1] >= 2 * image.shape[0] for _, image in images)
    columns, column_width = (2, 576) if wide else (4, 288)
    tiles = []
    for card, image in images:
        height = max(1, round(image.shape[0] * column_width / image.shape[1]))
        image = cv2.resize(image, (column_width, height), interpolation=cv2.INTER_AREA)
        band = np.full((SHEET_HEADER_HEIGHT, column_width, 3), 255, np.uint8)
        cv2.putText(band, f"SCENE {card.candidate_index}", (10, 33), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (0, 0, 0), 3, cv2.LINE_AA)
        tiles.append(cv2.vconcat([band, image]))
    ok, encoded = cv2.imencode(".jpg", _tile_grid(tiles, columns), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode the batch sheet")
    return encoded.tobytes()


# Trials of one cut mostly repeat the same clips, and each seek into long-GOP video costs about 0.1 s.
_CARDS: OrderedDict[tuple, bytes] = OrderedDict()
_CARDS_GUARD = Lock()
_CARDS_LIMIT = 512


def _file_version(file_path: str) -> Optional[tuple]:
    """Identify the file's current content cheaply; `None` leaves a missing file to the decoder's error."""
    try:
        stat = os.stat(file_path)
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _draw_cards(candidates: list[CandidateSegment], sample: Callable, size: tuple[int, int],
                labels: tuple[str, ...], kind: str, jpeg_quality: int) -> list[SceneCard]:
    """Encode the frames at `sample(candidate, fps)` per candidate, reusing cards of an unchanged file."""
    rows = list(enumerate(candidates))
    workers = min(4, len(rows) // 4)  # A short list costs less than opening the video again.
    if workers < 2:
        return _draw_rows(rows, sample, size, labels, kind, jpeg_quality)
    share = -(-len(rows) // workers)
    with ThreadPoolExecutor(workers, thread_name_prefix="clipflow-cards") as pool:
        parts = pool.map(lambda first: _draw_rows(rows[first:first + share], sample, size, labels, kind, jpeg_quality),
                         range(0, len(rows), share))
        return [card for part in parts for card in part]


def _draw_rows(rows: list[tuple[int, CandidateSegment]], sample: Callable, size: tuple[int, int],
               labels: tuple[str, ...], kind: str, jpeg_quality: int) -> list[SceneCard]:
    """Encode numbered candidates in order with this thread's own decoders."""
    cards: list[SceneCard] = []
    captures: dict[str, tuple[cv2.VideoCapture, Optional[tuple]]] = {}
    try:
        for index, candidate in rows:
            path = candidate.file_path
            if path not in captures:
                version = _file_version(path)
                capture = cv2.VideoCapture(path)
                if not capture.isOpened():
                    raise ValueError(f"Could not open video '{path}'.")
                captures[path] = capture, version
            capture, version = captures[path]
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            times = tuple(sample(candidate, fps))
            key = (path, version, times, size, labels, jpeg_quality)
            with _CARDS_GUARD:
                image = _CARDS.get(key)
                if image is not None:
                    _CARDS.move_to_end(key)
            if image is None:
                sheet = _make_contact_sheet([_read_frame(capture, t, fps) for t in times], *size, labels)
                ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if not ok:
                    raise ValueError(f"Could not encode {kind} card for candidate {index}.")
                image = encoded.tobytes()
                if version is not None:
                    with _CARDS_GUARD:
                        _CARDS[key] = image
                        while len(_CARDS) > _CARDS_LIMIT:
                            _CARDS.popitem(last=False)
            cards.append(SceneCard(index, image, "image/jpeg"))
    finally:
        for capture, _ in captures.values():
            capture.release()
    return cards


def create_scene_cards(
    candidates: list[CandidateSegment],
    width: int = SCENE_CARD_WIDTH,
    height: int = SCENE_CARD_HEIGHT,
    jpeg_quality: int = SCENE_CARD_JPEG_QUALITY,
    labels: tuple[str, str, str] = ("START", "PEAK", "END"),
    sample_times: Optional[Callable[[CandidateSegment, float], tuple[float, float, float]]] = None,
) -> list[SceneCard]:
    """Create one three-panel JPEG card per candidate.

    Args:
        candidates: Candidate segments to render.
        width: Contact-sheet width in pixels.
        height: Contact-sheet height in pixels.
        jpeg_quality: JPEG quality from 0 to 100.
        labels: Labels for start, peak, and end panels.
        sample_times: Rule returning three video-relative seconds for a candidate and its frame rate.

    Returns:
        Cards in candidate order, carrying zero-based indices.

    Raises:
        ValueError: If settings, source decoding, or encoding are invalid.
    """
    if width < 3 or height < 1:
        raise ValueError("Scene-card dimensions must be positive and fit three panels.")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100.")
    if len(labels) != 3:
        raise ValueError("Scene cards need exactly three panel labels.")

    def sample(candidate, fps):
        return sample_times(candidate, fps) if sample_times else sample_scene_times(candidate)

    logger.info("Creating %d scene cards at %dx%d", len(candidates), width, height)
    return _draw_cards(candidates, sample, (width, height), labels, "scene", jpeg_quality)


def create_frame_cards(
    candidates: list[CandidateSegment],
) -> list[SceneCard]:
    """Create one single-frame JPEG card per candidate, sampled at its middle frame.

    Returns:
        Cards in candidate order, carrying zero-based indices.

    Raises:
        ValueError: If source decoding or encoding fails.
    """
    def sample(candidate, fps):
        return (sample_trim_times(candidate, fps)[1],)

    return _draw_cards(candidates, sample, (384, 216), ("",), "frame", SCENE_CARD_JPEG_QUALITY)


def _sheet_capture(file_path, decoder_threads):
    """Limit concurrent FFmpeg decoders where supported, retaining the default backend as fallback."""
    if decoder_threads and hasattr(cv2, "CAP_PROP_N_THREADS"):
        try:
            capture = cv2.VideoCapture(file_path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, decoder_threads])
        except cv2.error:
            pass
        else:
            if capture.isOpened():
                return capture
            capture.release()
    return cv2.VideoCapture(file_path)


def create_timed_frame_sheets(
    file_path: str,
    times: Sequence[float],
    *,
    column_width: int = 384,
    columns: int = 4,
    per_sheet: int = 16,
    crop: Optional[Sequence[float]] = None,
    jpeg_quality: int = SCENE_CARD_JPEG_QUALITY,
    labels: Optional[Sequence[str]] = None,
    sample_stats: Optional[list[dict]] = None,
    decoder_threads: int = 0,
    header_height: int = SHEET_HEADER_HEIGHT,
    decoded: Optional[Mapping[int, np.ndarray]] = None,
) -> list[bytes]:
    """Return JPEG sheets of frames at `times` (source seconds), each headed by its number and time.

    Args:
        crop: `[x0, y0, x1, y1]` fractions of the frame to keep and enlarge; the whole frame when None.
        labels: One header per frame in place of its number and time.
        sample_stats: Append mean luma, dark pixel fraction and mean absolute BGR change in request order.
            Levels use 0–255. The first change is None.
        decoded: Full frames by source frame number that the caller already read; the rest are decoded here.

    Raises:
        ValueError: The video cannot be opened or a frame cannot be decoded or encoded.
    """
    capture = _sheet_capture(file_path, decoder_threads)
    if not capture.isOpened():
        raise ValueError(f"Could not open video '{file_path}'.")
    tiles = []
    previous = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        cursor = None
        for number, timestamp in enumerate(times):
            target = round(timestamp * fps)
            ready = decoded.get(target) if decoded else None
            # Nearby samples share a GOP. Avoid seeking back to its keyframe for each tile.
            if ready is not None:
                frame = ready
            elif cursor is not None and 0 <= target - cursor <= 24 and all(
                capture.grab() for _ in range(target - cursor)
            ):
                ok, frame = capture.read()
                if not ok or frame is None:
                    frame = _read_frame(capture, timestamp, fps)
            else:
                frame = _read_frame(capture, timestamp, fps)
            if ready is None:
                cursor = target + 1 if capture.get(cv2.CAP_PROP_POS_FRAMES) == target + 1 else None
            if crop:
                h, w = frame.shape[:2]
                frame = frame[round(crop[1] * h):round(crop[3] * h), round(crop[0] * w):round(crop[2] * w)]
            if sample_stats is not None:
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                sample_stats.append({
                    "mean_luma_255": round(float(gray.mean()), 2),
                    "fraction_below_32": round(float((gray < 32).mean()), 4),
                    "change_from_previous_sample_255": (
                        None if previous is None else round(float(cv2.absdiff(small, previous).mean()), 2)
                    ),
                })
                previous = small
            height = max(1, round(frame.shape[0] * column_width / frame.shape[1]))
            image = cv2.resize(frame, (column_width, height), interpolation=cv2.INTER_AREA)
            band = np.full((header_height, column_width, 3), 255, np.uint8)
            text = labels[number] if labels is not None else f"#{number}  {timestamp:.2f} s"
            scale = header_height / SHEET_HEADER_HEIGHT
            cv2.putText(band, text, (round(10 * scale), round(33 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (0, 0, 0), 2 if scale == 1 else 1, cv2.LINE_AA)
            tiles.append(cv2.vconcat([band, image]))
    finally:
        capture.release()
    sheets = []
    for first in range(0, len(tiles), per_sheet):
        group = tiles[first:first + per_sheet]
        ok, encoded = cv2.imencode(".jpg", _tile_grid(group, columns), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise ValueError("Could not encode a timed frame sheet")
        sheets.append(encoded.tobytes())
    return sheets


def find_inner_cuts(file_path: str, start: float, end: float, *, edge: float = 0.1) -> list[float]:
    """Return source times inside `[start, end)` where the picture changes at once, e.g. a missed cut.

    A frame differs from the one before by at least 4x the range's median change and 20 HSV levels;
    changes closer than 0.2 seconds, such as a flash, count once. Times within `edge` of either
    end are the shot's own cuts and are left out. Each time is the first frame of the new picture.

    Raises:
        ValueError: The video cannot be opened.
    """
    version = _file_version(file_path)
    scan = _inner_cuts if version is not None else _inner_cuts.__wrapped__
    return list(scan(file_path, version, start, end, edge))


class InnerCutScan:
    """Collect picture changes of one decoded range for `find_inner_cuts`."""

    def __init__(self) -> None:
        self._changes: list[tuple[float, float]] = []
        self._previous: Optional[np.ndarray] = None

    def add(self, timestamp: float, frame: np.ndarray) -> None:
        """Compare the next full BGR frame with the one before."""
        small = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        small = small.astype(np.float32)
        if self._previous is not None:
            self._changes.append((timestamp, float(np.abs(small - self._previous).mean())))
        self._previous = small

    def cuts(self, start: float, end: float, *, edge: float = 0.1) -> list[float]:
        """Return the cuts by the rules of `find_inner_cuts`."""
        if not self._changes:
            return []
        threshold = max(20.0, 4 * float(np.median([d for _, d in self._changes])))
        found: list[float] = []
        for timestamp, difference in self._changes:
            if difference < threshold or not start + edge <= timestamp <= end - edge:
                continue
            if found and timestamp - found[-1] < 0.2:
                continue
            found.append(round(timestamp, 2))
        return found


@lru_cache(maxsize=2048)
def _inner_cuts(file_path: str, version: Optional[tuple], start: float, end: float,
                edge: float) -> tuple[float, ...]:
    """Decode the range once per file `version`."""
    capture = cv2.VideoCapture(file_path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video '{file_path}'.")
    scan = InnerCutScan()
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        while True:
            ok, frame = capture.read()
            # Read after decoding: before it, the position is the previous frame's time.
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or timestamp >= end:
                break
            scan.add(timestamp, frame)
    finally:
        capture.release()
    return tuple(scan.cuts(start, end, edge=edge))
