"""Create and inspect workspace masks on an explicit video frame grid."""

import os
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Any, Optional

import av
import cv2
import numpy as np

from clipflow.core.workspace import Workspace
from clipflow.picture.rendering.stream_info import frame_count, preview_stream
from clipflow.picture.segmentation.mask_store import MaskStore

if TYPE_CHECKING:
    from clipflow.picture.segmentation.sam2_backend import SamVideoTracker


def select_frames(samples: Iterable[np.ndarray], count: int) -> list[int]:
    """Return ordered relative indices that sample the shot and transient changes."""
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("Choose 1 to 8 frames.")
    recent: deque[tuple[np.ndarray, int]] = deque(maxlen=3)
    scores: list[float] = []
    for mask in samples:
        small = cv2.resize(mask, (160, 90), interpolation=cv2.INTER_AREA)
        active = small >= 128
        area = int(active.sum())
        scores.append(float(area == 0))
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
                overlap = np.bincount(labels.ravel().astype(np.intp), weights=(a | c).ravel(), minlength=len(stats))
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


def _label(tile: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((24, tile.shape[1], 3), (38, 28, 21), np.uint8)
    cv2.putText(bar, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (242, 235, 219), 1, cv2.LINE_AA)
    return np.vstack((bar, tile))


def _tint(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Color the masked part at half strength."""
    weight = mask[..., None].astype(np.float32) / 510
    return (image * (1 - weight) + weight * np.array([240, 200, 12], np.float32)).astype(np.uint8)


def _review_column(image: np.ndarray, mask: np.ndarray, frame: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a labeled BGR column and full-resolution coverage."""
    h, w = mask.shape
    if image.shape[:2] != (h, w):
        raise ValueError("Mask and source geometry differ.")
    scale = min(320 / w, 240 / h)
    dims = max(1, round(w * scale)), max(1, round(h * scale))

    def tile(pixels: np.ndarray) -> np.ndarray:
        small = cv2.resize(pixels, dims, interpolation=cv2.INTER_AREA)
        result = np.zeros((dims[1], 320, 3), np.uint8)
        x = (320 - dims[0]) // 2
        result[:, x : x + dims[0]] = small
        return result

    rgb = tile(image)
    alpha = tile(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    current = _label(_tint(rgb, alpha[..., 0]), f"#{frame}")
    stats = {"frame": frame, "coverage": round(float(mask.mean()) / 255, 6)}
    return np.vstack((current, _label(alpha, "Coverage"))), stats


_sam_lock = Lock()


class _Predictors:
    """Keep only the current local image network and its lazily loaded tracker."""

    def __init__(self) -> None:
        self.reuse = False
        self.clear()

    def clear(self) -> None:
        """Forget the loaded networks."""
        self.key: Optional[tuple] = None
        self.image: Any = None
        self.video: Optional[SamVideoTracker] = None

    def tracker(self, model: str) -> "SamVideoTracker":
        """Load the tracker on first use."""
        from clipflow.picture.segmentation.sam2_backend import SamVideoTracker

        if self.video is None:
            self.video = SamVideoTracker(model)
        return self.video


_predictors = _Predictors()


def _model_key(model: str) -> tuple:
    """Identify the files and settings of a model, so replaced weights load again."""
    from clipflow.picture.segmentation.sam2_backend import active_onnx_folder, resolve_model

    exported = active_onnx_folder(model)
    if exported is not None:
        files = (path.stat() for path in sorted(exported.iterdir()))
        return (model, exported.resolve(), *((stat.st_ino, stat.st_size, stat.st_mtime_ns) for stat in files))
    config, weights, device, overrides = resolve_model(model)
    stat = weights.stat()
    return (model, config, weights.resolve(), stat.st_ino, stat.st_size, stat.st_mtime_ns, device, *overrides)


@contextmanager
def _session(model: str) -> Iterator[_Predictors]:
    """Serialize use, drop failed predictors and never share shot state."""
    from clipflow.picture.segmentation.sam2_backend import SamSegmenter

    with _sam_lock:
        try:
            reuse = os.environ.get("CLIPFLOW_SAM_CACHE") != "0"
            key = _model_key(model)
            if key != _predictors.key or not reuse:
                _predictors.clear()
                _predictors.image = SamSegmenter(model)
                _predictors.key = key
            _predictors.reuse = reuse
            yield _predictors
            if not reuse:
                _predictors.clear()
        except BaseException:
            _predictors.clear()
            raise


def registry(ws: Workspace) -> MaskStore:
    """Check the registry and archive directory before reading or writing."""
    store = MaskStore(ws.root)
    ws.contained(ws.root / "masks")
    ws.contained(store.path)
    return store


def _frames(path: Path, indices: Sequence[int]) -> Iterator[np.ndarray]:
    """Read increasing absolute indices, converting only requested frames to BGR."""
    cursor = 0
    # Retry by ordinal when a seek misses the requested frame or the clock is ambiguous.
    for seek in (True, False):
        with av.open(str(path)) as media:
            stream = media.streams.video[0]
            rate, origin = stream.average_rate, stream.start_time
            step = None
            if seek and indices[0] and rate and rate == stream.base_rate and stream.time_base and origin is not None:
                step = 1 / (rate * stream.time_base)
                try:
                    media.seek(origin + int(indices[0] * step), stream=stream, backward=True)
                except av.FFmpegError:
                    continue
            for index, frame in enumerate(media.decode(stream)):
                if step is not None:
                    if frame.pts is None:
                        break
                    position = (frame.pts - origin) / step
                    if position < indices[cursor] - 0.1:
                        continue
                    if abs(position - indices[cursor]) > 0.1:
                        break
                elif index != indices[cursor]:
                    continue
                yield frame.to_ndarray(format="bgr24")
                cursor += 1
                if cursor == len(indices):
                    return
            if step is None:
                break
    raise ValueError("Incomplete mask interval.")


def _source(ws: Workspace, video: str, start: int, count: int) -> tuple[Path, Fraction]:
    """Return the path and rate of a video that holds the requested frames."""
    path = ws.video(video, allow_generated=True)
    meta = preview_stream(path, any_color=True)  # Finding a shape needs no exact color.
    if meta.get("avg_frame_rate") in (None, "0/0") or meta.get("r_frame_rate") in (None, "0/0"):
        raise ValueError("Base video must declare a usable frame rate")
    rate = Fraction(meta["avg_frame_rate"])
    if rate != Fraction(meta["r_frame_rate"]) or not 1 <= rate <= 240:
        raise ValueError("Use a constant-rate base video between 1 and 240 fps")
    total = frame_count(path)
    if start < 0 or count <= 0 or start + count > total:
        raise ValueError("Invalid mask frame interval.")
    return path, rate


def segment(
    ws: Workspace, video: str, mask_id: str, start: int, count: int, seed_frame: int,
    box: tuple[float, float, float, float], positive: Sequence[tuple[float, float]],
    negative: Sequence[tuple[float, float]], model: str, *, ranked: bool = False,
) -> dict:
    """Find an object on one frame, track it over a shot and save the masks under a new name.

    Args:
        start: Absolute first frame of the shot. `count` is its length.
        seed_frame: Absolute frame that the box and points describe.
        box: Left, top, right and bottom edges in source pixels.
        positive: Points on the object in source pixels. `negative` points lie outside it.
        ranked: Compare several predictions and keep the one that fits the box and points best.
    """
    store = registry(ws)
    path, rate = _source(ws, video, start, count)
    index = seed_frame - start
    if not 0 <= index < count:
        raise ValueError("Seed must fall inside the selected interval.")
    source = path.relative_to(ws.root).as_posix()
    store.require_new(mask_id)
    with _session(model) as predictors, TemporaryDirectory() as folder:
        for i, frame in enumerate(_frames(path, range(start, start + count))):
            if i == index:
                try:
                    seed = predictors.image.segment(
                        frame, box, positive=tuple(positive), negative=tuple(negative),
                        **({"ranked": True} if ranked else {})
                    )
                finally:
                    predictors.image.reset()
                    if not predictors.reuse:
                        predictors.image = None
                if not seed.any():
                    raise ValueError("Empty prediction. Revise the box or points.")
            if count > 1 and not cv2.imwrite(
                str(Path(folder) / f"{i:06}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 98]
            ):
                raise OSError("Cannot prepare tracking frame.")
        if count == 1:
            masks: Iterable[np.ndarray] = (seed,)
        else:
            seq = predictors.tracker(model).track(folder, seed, start_frame=index)
            masks = (mask for _, mask in seq)
        recipe = dict(seed_frame=seed_frame, box=box, positive=positive, negative=negative, model=model)
        if ranked:
            recipe["ranked"] = True
        result = store.save(
            mask_id, masks, "sam2", recipe, frame_count=count, source_id=source, start_frame=start, fps=rate
        )
    return {"mask_id": mask_id, **result.model_dump(mode="json", exclude={"id"})}


def _enclosed_areas(mask: np.ndarray) -> np.ndarray:
    """Measure eight-connected gaps that do not touch the frame border."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((mask < 128).astype(np.uint8), connectivity=8)
    x, y, width, height, area = stats[1:].T
    inside = (x > 0) & (y > 0) & (x + width < mask.shape[1]) & (y + height < mask.shape[0])
    return area[inside]


def inspect_sequence(ws: Workspace, mask_id: str, frames: Optional[list[int]] = None, count: int = 5,
                     video: Optional[str] = None) -> tuple[dict[str, Any], bytes]:
    """Draw up to eight frames of a mask over its video.

    Args:
        frames: Absolute frame numbers. Omit them to pick `count` telling frames.
        video: Reject a mask that belongs to another video.

    Returns:
        The coverage and gaps of every frame, and a JPEG.
    """
    store = registry(ws)
    track = store.resolve(mask_id)
    if video is not None and ws.video(video, allow_generated=True) != ws.video(track.source_id, allow_generated=True):
        raise ValueError("The selected mask belongs to a different video.")
    if not 1 <= count <= 8:
        raise ValueError("Choose 1 to 8 frames.")
    if frames is None:
        indices = select_frames(store.iter_frames(track), count)
        chosen = [track.start_frame + i for i in indices]
    else:
        if not 1 <= len(frames) <= 8 or len(set(frames)) != len(frames):
            raise ValueError("Supply 1 to 8 distinct absolute frames.")
        for index in frames:
            track.frame_at(index)
        chosen = sorted(frames)
    path = ws.video(track.source_id, allow_generated=True)
    columns, stats = [], []
    masks = store.iter_frames(track, chosen)
    for i, image, mask in zip(chosen, _frames(path, chosen), masks, strict=True):
        column, info = _review_column(image, mask, i)
        holes = _enclosed_areas(mask)
        if holes.size:
            info["enclosed_gaps"] = dict(count=int(holes.size), min_px=int(holes.min()), max_px=int(holes.max()))
        columns.append(column)
        stats.append(info)
    ok, encoded = cv2.imencode(".jpg", np.hstack(columns), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not encode mask review.")
    return {
        "mask_id": mask_id,
        "selection": "change and coverage" if frames is None else "explicit",
        "frames": stats,
    }, encoded.tobytes()
