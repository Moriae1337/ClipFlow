"""Build contact sheets for scene review and inspect cuts inside a shot."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from typing import Optional

import cv2
import numpy as np

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.scenes.motion_analysis import capture_rate
from clipflow.source.scenes.shot_bounds import (
    CUT_CARD_SIZE,
    FRAME_CARD_SIZE,
    SCENE_CARD_JPEG_QUALITY,
    card_times,
)


def source_rate(file_path: str) -> float:
    """Return the frame rate that numbers this file's frames in `create_timed_frame_sheets`."""
    capture = cv2.VideoCapture(file_path)
    try:
        return capture_rate(capture)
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


def compose_batch_sheet(cards: Sequence[bytes], first_index: int = 0) -> bytes:
    """Tile ordered JPEG cards with scene numbers continuing across pages."""
    if not cards:
        raise ValueError("A batch sheet needs at least one scene card")
    images = []
    for index, card in enumerate(cards, first_index):
        image = cv2.imdecode(np.frombuffer(card, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Scene card {index} is not a decodable image")
        images.append(image)
    # One taller card would be stretched to 576 px wide, so only all-strip requests go wide.
    wide = all(image.shape[1] >= 2 * image.shape[0] for image in images)
    columns, column_width = (2, 576) if wide else (4, 288)
    tiles = []
    for index, image in enumerate(images, first_index):
        height = max(1, round(image.shape[0] * column_width / image.shape[1]))
        image = cv2.resize(image, (column_width, height), interpolation=cv2.INTER_AREA)
        band = np.full((SHEET_HEADER_HEIGHT, column_width, 3), 255, np.uint8)
        cv2.putText(band, f"SCENE {index}", (10, 33), cv2.FONT_HERSHEY_SIMPLEX,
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


def create_scene_cards(candidates: list[CandidateSegment], *, middle_only: bool = False) -> list[bytes]:
    """Encode JPEG cards in source-list order, sharing a decoder within each worker."""
    workers = min(4, len(candidates) // 4)  # Short lists cost less than opening the video again.
    if workers < 2:
        return _draw_rows(candidates, 0, middle_only)
    share = -(-len(candidates) // workers)

    def draw(first: int) -> list[bytes]:
        return _draw_rows(candidates[first:first + share], first, middle_only)

    with ThreadPoolExecutor(workers, thread_name_prefix="clipflow-cards") as pool:
        return [card for part in pool.map(draw, range(0, len(candidates), share)) for card in part]


def _draw_rows(rows: list[CandidateSegment], first: int, middle_only: bool) -> list[bytes]:
    """Reuse cards only while the file version, frame times and layout match."""
    size = FRAME_CARD_SIZE if middle_only else CUT_CARD_SIZE
    labels = ("",) if middle_only else ("START", "MIDDLE", "END")
    cards: list[bytes] = []
    captures: dict[str, tuple[cv2.VideoCapture, Optional[tuple]]] = {}
    try:
        for index, candidate in enumerate(rows, first):
            path = candidate.file_path
            if path not in captures:
                version = _file_version(path)
                capture = cv2.VideoCapture(path)
                if not capture.isOpened():
                    raise ValueError(f"Could not open video '{path}'.")
                captures[path] = capture, version
            capture, version = captures[path]
            fps = capture_rate(capture)
            times = card_times(candidate, fps, middle_only=middle_only)
            key = (path, version, times, size, labels, SCENE_CARD_JPEG_QUALITY)
            with _CARDS_GUARD:
                image = _CARDS.get(key)
                if image is not None:
                    _CARDS.move_to_end(key)
            if image is None:
                sheet = _make_contact_sheet([_read_frame(capture, t, fps) for t in times], *size, labels)
                ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, SCENE_CARD_JPEG_QUALITY])
                if not ok:
                    kind = "frame" if middle_only else "scene"
                    raise ValueError(f"Could not encode {kind} card for candidate {index}.")
                image = encoded.tobytes()
                if version is not None:
                    with _CARDS_GUARD:
                        _CARDS[key] = image
                        while len(_CARDS) > _CARDS_LIMIT:
                            _CARDS.popitem(last=False)
            cards.append(image)
    finally:
        for capture, _ in captures.values():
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
        fps = capture_rate(capture)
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
