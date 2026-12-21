"""Scene and description contact-sheet card generation for visual models."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.models import SceneCard
from clipflow.scenes.refinement.shot_bounds import inclusive_frame_bounds, scene_anchor_times, scene_peak_time
from clipflow.scenes.settings import (
    DESCRIPTION_FRAME_LIMIT,
    FRAME_LIMIT_ERROR,
    SCENE_CARD_HEIGHT,
    SCENE_CARD_JPEG_QUALITY,
    SCENE_CARD_WIDTH,
    valid_frame_limit,
)
from clipflow.tracing import annotate_trace, traced

logger = logging.getLogger(__name__)


# --- Frame sampling helpers ---


def sample_scene_times(candidate: CandidateSegment) -> tuple[float, float, float]:
    """Return start, impact, and end anchors in video-relative seconds.

    :param candidate: Candidate segment with source bounds.
    :returns: Three anchor timestamps in seconds.
    """
    return scene_anchor_times(candidate)


def sample_trim_times(candidate: CandidateSegment, fps: float) -> tuple[float, float, float]:
    """Return first, middle, and last frame times in video-relative seconds.

    :param candidate: Candidate segment with source bounds.
    :param fps: Video frame rate.
    :returns: Three frame timestamps in seconds.
    """
    first, last = inclusive_frame_bounds(candidate, fps)
    return first / fps, ((first + last) // 2) / fps, last / fps


def sample_description_times(candidate: CandidateSegment, fps: float, max_frames: int = DESCRIPTION_FRAME_LIMIT) -> list[float]:
    """Sample three anchors plus bounded 2 fps evidence for longer shots.

    :param candidate: Candidate segment to sample.
    :param fps: Video frame rate.
    :param max_frames: Sample cap from 3 to 24, retaining all distinct anchors.
    :returns: Unique video-frame timestamps in chronological, video-relative seconds.
    :raises ValueError: If frame rate or sample cap is invalid.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Source frame rate must be positive and finite.")
    if not valid_frame_limit(max_frames):
        raise ValueError(FRAME_LIMIT_ERROR + ".")
    first, last = inclusive_frame_bounds(candidate, fps)
    anchors = sorted({max(first, min(last, round(t * fps))) for t in sample_scene_times(candidate)})
    if candidate.duration <= 1.5:
        return [frame / fps for frame in anchors]
    start, end = anchors[0] / fps, anchors[-1] / fps
    step_count = math.floor((end - start) * 2)
    slots = max_frames - len(anchors)
    if slots == 0:
        return [frame / fps for frame in anchors]
    sample_indices: Sequence[int]
    if step_count <= max_frames:
        sample_indices = range(1, step_count + 1)
    else:
        sample_indices = [round(1 + i * (step_count - 1) / max(1, slots - 1)) for i in range(slots)]
    regular = sorted(
        {max(first, min(last, round((start + i / 2) * fps))) for i in sample_indices} - set(anchors)
    )
    if len(regular) > slots:
        regular = [regular[round(i * (len(regular) - 1) / max(1, slots - 1))] for i in range(slots)]
    frames = set(anchors) | set(regular)
    return [frame / fps for frame in sorted(frames)]


# --- Frame decoding and image comparison ---


def _read_frame(capture: cv2.VideoCapture, timestamp: float, fps: float) -> np.ndarray:
    """Seek to a source frame and decode it.

    :param capture: Open OpenCV video capture object.
    :param timestamp: Video-relative seconds.
    :param fps: Video frame rate.
    :returns: Decoded BGR image frame.
    :raises ValueError: If the frame cannot be decoded.
    """
    capture.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp * fps))
    ok, frame = capture.read()
    if not ok or frame is None:
        raise ValueError(f"Could not extract frame at {timestamp:.3f}s.")
    return frame


def _frame_proxy(frame: np.ndarray) -> np.ndarray:
    """Keep colour and enough spatial detail to notice small local changes."""
    return cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)


def _almost_identical(first: np.ndarray, second: np.ndarray, anchor: bool) -> bool:
    """Require low global, changed-area and local differences simultaneously."""
    difference = np.max(np.abs(first - second), axis=2)
    mean_limit, area_limit, local_limit = (0.3, 0.001, 1.5) if anchor else (0.6, 0.005, 3.0)
    local_means = cv2.resize(difference, (20, 12), interpolation=cv2.INTER_AREA)
    return bool(
        difference.mean() <= mean_limit
        and np.mean(difference > 4.0) <= area_limit
        and float(np.max(local_means)) <= local_limit
    )


def filter_description_frames(
    frames: list[np.ndarray], times: list[float], peak_time: float
) -> tuple[list[np.ndarray], list[float]]:
    """Remove redundant samples, retaining peak and final anchors conservatively.

    :param frames: Decoded BGR frames.
    :param times: Chronological video-relative seconds aligned with ``frames``.
    :param peak_time: Video-relative peak-motion time in seconds.
    :returns: Retained frames and aligned timestamps.
    :raises ValueError: If frames and times are empty or misaligned.
    """
    if not frames or len(frames) != len(times):
        raise ValueError("Provide matching, nonempty frames and timestamps.")
    peak_index = min(range(len(times)), key=lambda i: abs(times[i] - peak_time))
    kept = [0]
    proxies = [_frame_proxy(frame) for frame in frames]
    for index in range(1, len(frames)):
        previous = kept[-1]
        final = index == len(frames) - 1
        protected = final or index == peak_index or previous == peak_index
        if not _almost_identical(proxies[previous], proxies[index], protected):
            kept.append(index)
        elif final or index == peak_index:
            kept[-1] = index
    return [frames[i] for i in kept], [times[i] for i in kept]


# --- Contact sheet rendering ---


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


# --- Public card creation APIs ---


# Header band height in pixels above each scene in a batch sheet.
SHEET_HEADER_HEIGHT = 44


def compose_batch_sheet(
    cards: Sequence[SceneCard],
    *,
    column_width: Optional[int] = None,
    columns: Optional[int] = None,
    quality: int = 85,
) -> bytes:
    """Tile one request's scene cards into a single labelled JPEG.

    For agents that inspect one image per step: tiles keep ``scene_id`` order and carry large
    ``SCENE <scene_id>`` headers; shorter tiles in a row are padded with black. Omitted layout:
    2 x 576 px only when every card is a wide strip, otherwise 4 x 288 px.

    :raises ValueError: No cards, an undecodable card or a failed JPEG encode.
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
    columns = columns or (2 if wide else 4)
    column_width = column_width or (576 if wide else 288)
    if column_width < 64 or not 1 <= columns <= 4:
        raise ValueError("Use a column width of at least 64 px and 1-4 columns")
    tiles = []
    for card, image in images:
        height = max(1, round(image.shape[0] * column_width / image.shape[1]))
        image = cv2.resize(image, (column_width, height), interpolation=cv2.INTER_AREA)
        band = np.full((SHEET_HEADER_HEIGHT, column_width, 3), 255, np.uint8)
        cv2.putText(band, f"SCENE {card.candidate_index}", (10, 33), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (0, 0, 0), 3, cv2.LINE_AA)
        tiles.append(cv2.vconcat([band, image]))
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start:start + columns]
        tallest = max(tile.shape[0] for tile in row)
        row = [cv2.copyMakeBorder(t, 0, tallest - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
               for t in row]
        row += [np.zeros_like(row[0])] * (columns - len(row))
        rows.append(cv2.hconcat([cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(90, 90, 90))
                                 for t in row]))
    ok, encoded = cv2.imencode(".jpg", cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode the batch sheet")
    return encoded.tobytes()


@traced("video.create_scene_cards")
def create_scene_cards(
    candidates: list[CandidateSegment],
    width: int = SCENE_CARD_WIDTH,
    height: int = SCENE_CARD_HEIGHT,
    jpeg_quality: int = SCENE_CARD_JPEG_QUALITY,
    labels: tuple[str, str, str] = ("START", "PEAK", "END"),
    sample_times: Optional[Callable[[CandidateSegment, float], tuple[float, float, float]]] = None,
) -> list[SceneCard]:
    """Create one three-panel JPEG card per candidate.

    :param candidates: Candidate segments to render.
    :param width: Contact-sheet width in pixels.
    :param height: Contact-sheet height in pixels.
    :param jpeg_quality: JPEG quality from 0 to 100.
    :param labels: Labels for start, peak, and end panels.
    :param sample_times: Rule returning three video-relative seconds for a candidate and its frame rate.
    :returns: Cards in candidate order, carrying zero-based indices.
    :raises ValueError: If settings, source decoding, or encoding are invalid.
    """
    if width < 3 or height < 1:
        raise ValueError("Scene-card dimensions must be positive and fit three panels.")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100.")
    if len(labels) != 3:
        raise ValueError("Scene cards need exactly three panel labels.")

    cards: list[SceneCard] = []
    captures: dict[str, cv2.VideoCapture] = {}
    logger.info("Creating %d scene cards at %dx%d", len(candidates), width, height)
    try:
        for index, candidate in enumerate(candidates):
            capture = captures.get(candidate.file_path)
            if capture is None:
                capture = cv2.VideoCapture(candidate.file_path)
                if not capture.isOpened():
                    raise ValueError(f"Could not open video '{candidate.file_path}'.")
                captures[candidate.file_path] = capture

            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            times = sample_times(candidate, fps) if sample_times else sample_scene_times(candidate)
            frames = [_read_frame(capture, timestamp, fps) for timestamp in times]
            sheet = _make_contact_sheet(frames, width, height, labels)
            ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if not ok:
                raise ValueError(f"Could not encode scene card for candidate {index}.")
            cards.append(SceneCard(index, encoded.tobytes(), "image/jpeg"))
            if (index + 1) % 25 == 0 or index + 1 == len(candidates):
                logger.info("Created %d/%d scene cards", index + 1, len(candidates))
    finally:
        for capture in captures.values():
            capture.release()

    return cards


@traced("video.create_frame_cards")
def create_frame_cards(
    candidates: list[CandidateSegment],
    width: int = 384,
    height: int = 216,
    jpeg_quality: int = SCENE_CARD_JPEG_QUALITY,
) -> list[SceneCard]:
    """Create one single-frame JPEG card per candidate, sampled at its middle frame.

    :returns: Cards in candidate order, carrying zero-based indices.
    :raises ValueError: If settings, source decoding, or encoding are invalid.
    """
    if width < 1 or height < 1:
        raise ValueError("Frame-card dimensions must be positive.")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100.")
    cards: list[SceneCard] = []
    captures: dict[str, cv2.VideoCapture] = {}
    try:
        for index, candidate in enumerate(candidates):
            capture = captures.get(candidate.file_path)
            if capture is None:
                capture = cv2.VideoCapture(candidate.file_path)
                if not capture.isOpened():
                    raise ValueError(f"Could not open video '{candidate.file_path}'.")
                captures[candidate.file_path] = capture
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            frame = _read_frame(capture, sample_trim_times(candidate, fps)[1], fps)
            tile = _make_contact_sheet([frame], width, height, ("",))
            ok, encoded = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if not ok:
                raise ValueError(f"Could not encode frame card for candidate {index}.")
            cards.append(SceneCard(index, encoded.tobytes(), "image/jpeg"))
    finally:
        for capture in captures.values():
            capture.release()
    return cards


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
) -> list[bytes]:
    """Return JPEG sheets of frames at ``times`` (source seconds), each headed by its number and time.

    :param crop: ``[x0, y0, x1, y1]`` fractions of the frame to keep and enlarge; the whole frame when None.
    :param labels: One header per frame in place of its number and time.
    :param sample_stats: Append mean luma, dark pixel fraction and mean absolute BGR change
        in request order. Levels use 0–255. The first change is None.
    :raises ValueError: The video cannot be opened or a frame cannot be decoded or encoded.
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
            # Nearby samples share a GOP. Avoid seeking back to its keyframe for each tile.
            if cursor is not None and 0 <= target - cursor <= 24 and all(
                capture.grab() for _ in range(target - cursor)
            ):
                ok, frame = capture.read()
                if not ok or frame is None:
                    frame = _read_frame(capture, timestamp, fps)
            else:
                frame = _read_frame(capture, timestamp, fps)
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
            band = np.full((SHEET_HEADER_HEIGHT, column_width, 3), 255, np.uint8)
            text = labels[number] if labels is not None else f"#{number}  {timestamp:.2f} s"
            cv2.putText(band, text, (10, 33), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 0, 0), 2, cv2.LINE_AA)
            tiles.append(cv2.vconcat([band, image]))
    finally:
        capture.release()
    sheets = []
    for first in range(0, len(tiles), per_sheet):
        group = tiles[first:first + per_sheet]
        rows = []
        for start in range(0, len(group), columns):
            row = group[start:start + columns]
            tallest = max(tile.shape[0] for tile in row)
            row = [cv2.copyMakeBorder(t, 0, tallest - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                   for t in row]
            row += [np.zeros_like(row[0])] * (columns - len(row))
            rows.append(cv2.hconcat([cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(90, 90, 90))
                                     for t in row]))
        ok, encoded = cv2.imencode(".jpg", cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise ValueError("Could not encode a timed frame sheet")
        sheets.append(encoded.tobytes())
    return sheets


def find_inner_cuts(file_path: str, start: float, end: float, *, merge: float = 0.2,
                    edge: float = 0.1) -> list[float]:
    """Return source times inside ``[start, end)`` where the picture changes at once, e.g. a missed cut.

    A frame differs from the one before by at least 4x the range's median change and 20 HSV levels;
    changes closer than ``merge`` seconds, such as a flash, count once. Times within ``edge`` of either
    end are the shot's own cuts and are left out. Each time is the first frame of the new picture.

    :raises ValueError: The video cannot be opened.
    """
    capture = cv2.VideoCapture(file_path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video '{file_path}'.")
    changes, previous = [], None
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        while True:
            ok, frame = capture.read()
            # Read after decoding: before it, the position is the previous frame's time.
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or timestamp >= end:
                break
            small = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
            small = small.astype(np.float32)
            if previous is not None:
                changes.append((timestamp, float(np.abs(small - previous).mean())))
            previous = small
    finally:
        capture.release()
    if not changes:
        return []
    threshold = max(20.0, 4 * float(np.median([d for _, d in changes])))
    cuts: list[float] = []
    for timestamp, difference in changes:
        if difference < threshold or not start + edge <= timestamp <= end - edge:
            continue
        if cuts and timestamp - cuts[-1] < merge:
            continue
        cuts.append(round(timestamp, 2))
    return cuts


@traced("video.create_description_cards")
def create_description_cards(
    candidates: list[CandidateSegment], max_frames: int = DESCRIPTION_FRAME_LIMIT
) -> tuple[list[SceneCard], list[list[float]]]:
    """Create chronological grids, read left to right and then top to bottom.

    :param candidates: Candidate segments to render.
    :param max_frames: Maximum frames sampled per scene card.
    :returns: Cards and retained video-relative seconds, both in candidate order.
    :raises ValueError: If sampling limits, source decoding, or encoding are invalid.
    """
    if not valid_frame_limit(max_frames):
        raise ValueError(FRAME_LIMIT_ERROR + ".")
    cards, sampled_times = [], []
    total_sampled, total_retained = 0, 0
    captures: dict[str, cv2.VideoCapture] = {}
    try:
        for index, candidate in enumerate(candidates):
            capture = captures.get(candidate.file_path)
            if capture is None:
                capture = cv2.VideoCapture(candidate.file_path)
                captures[candidate.file_path] = capture
                if not capture.isOpened():
                    raise ValueError(f"Could not open video '{candidate.file_path}'.")
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            times = sample_description_times(candidate, fps, max_frames)
            frames = [_read_frame(capture, t, fps) for t in times]
            before = len(frames)
            peak = scene_peak_time(candidate)
            frames, times = filter_description_frames(frames, times, peak)
            total_sampled += before
            total_retained += len(frames)
            logger.info("Description candidate %d: kept %d/%d frames", index, len(frames), before)
            panels = [
                _make_contact_sheet([frame], 384, 240, (f"{t:.3f}s",)) for frame, t in zip(frames, times)
            ]
            columns = min(3, len(panels))
            while len(panels) % columns:
                panels.append(np.zeros_like(panels[0]))
            sheet = cv2.vconcat(
                [cv2.hconcat(panels[i : i + columns]) for i in range(0, len(panels), columns)]
            )
            ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, SCENE_CARD_JPEG_QUALITY])
            if not ok:
                raise ValueError(f"Could not encode description card for candidate {index}.")
            cards.append(SceneCard(index, encoded.tobytes(), "image/jpeg"))
            sampled_times.append(times)
    finally:
        for capture in captures.values():
            capture.release()
    annotate_trace(
        sampled_frames=total_sampled,
        retained_frames=total_retained,
        removed_frames=total_sampled - total_retained,
    )
    return cards, sampled_times


def export_scene_cards(cards: list[SceneCard], directory: Path) -> list[Path]:
    """Write in-memory scene images for visual inspection.

    :param cards: List of SceneCard objects.
    :param directory: Destination directory path.
    :returns: Written paths sorted by candidate index.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for card in sorted(cards, key=lambda item: item.candidate_index):
        path = directory / f"scene_{card.candidate_index:04d}.jpg"
        path.write_bytes(card.image_bytes)
        paths.append(path)
    logger.info("Exported %d scene cards to %s", len(paths), directory)
    return paths
