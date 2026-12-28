"""Create and revise workspace masks on an explicit video frame grid."""

import os
from collections import deque
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import av
import cv2
import numpy as np

from clipflow.core.contracts.mask import MaskRegistry
from clipflow.picture.rendering.overlay_sources import base_composition
from clipflow.picture.segmentation.mask_registry import MaskRegistryStore
from clipflow.picture.segmentation.mask_tools import enclosed_areas
from clipflow.picture.segmentation.storage import MaskRevision


def select_frames(samples, count: int, *, comparison=None) -> list[int]:
    """Return ordered relative indices. Scores flag change, not necessarily a defect."""
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("Choose 1 to 8 frames.")
    recent: deque = deque(maxlen=3)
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


_sam_lock = Lock()


class _Predictors:
    """Keep only the current local image network and its lazily loaded tracker."""

    def __init__(self):
        self.reuse = False
        self.clear()

    def clear(self):
        self.key = self.image = self.video = None

    def tracker(self, model):
        from clipflow.picture.segmentation.sam2_backend import SamVideoTracker

        if self.video is None:
            self.video = SamVideoTracker(model)
        return self.video


_predictors = _Predictors()


def _model_key(model):
    from clipflow.picture.segmentation.sam2_backend import active_onnx_folder, resolve_model

    exported = active_onnx_folder(model)
    if exported is not None:
        files = (path.stat() for path in sorted(exported.iterdir()))
        return (model, exported.resolve(), *((stat.st_ino, stat.st_size, stat.st_mtime_ns) for stat in files))
    config, weights, device, overrides = resolve_model(model)
    stat = weights.stat()
    return (
        model,
        config,
        weights.resolve(),
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        device,
        tuple(overrides),
    )


@contextmanager
def _session(model):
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


def registry(ws):
    """Check the registry and archive directory before reading or writing."""
    store = MaskRegistryStore(ws.root)
    ws.contained(ws.root / "masks")
    ws.contained(store.path)
    return store


def _frames(path, start, count, fmt):
    with av.open(str(path)) as media:
        for index, frame in enumerate(media.decode(video=0)):
            if index >= start:
                yield frame.to_ndarray(format=fmt)
            if index + 1 == start + count:
                return
    raise ValueError("Incomplete mask interval.")


def _source(ws, video, start, count):
    path = ws.video(video, allow_generated=True)
    grid = base_composition(path, path.relative_to(ws.root).as_posix(), "mask")
    if start < 0 or count <= 0 or start + count > grid.duration_frames:
        raise ValueError("Invalid mask frame interval.")
    return path, grid


def key_video(ws, video, mask_id, start, count, key):
    """Generate a keyed revision from straight RGBA frames."""
    path, grid = _source(ws, video, start, count)
    result = registry(ws).register_key(
        mask_id,
        _frames(path, start, count, "rgba"),
        source_id=grid.layers[0].source_id,
        start_frame=start,
        fps=grid.fps,
        **key.model_dump(),
    )
    return {"mask_id": mask_id, **result.model_dump(mode="json")}


def segment(ws, video, mask_id, start, count, seed_frame, box, positive, negative, model, previous=None, *, ranked=False):
    """Track from a prompt or replace only the tail of an existing revision."""
    store = registry(ws)
    path, grid = _source(ws, video, start, count)
    index = seed_frame - start
    if not 0 <= index < count:
        raise ValueError("Seed must fall inside the selected interval.")
    source = grid.layers[0].source_id
    if previous:
        previous.track.validate_compatibility(
            source_id=source,
            width=grid.width,
            height=grid.height,
            fps=grid.fps,
            total_frames=grid.duration_frames,
        )
    with _session(model) as predictors, TemporaryDirectory() as folder:
        first = index if previous else 0
        for i, frame in enumerate(_frames(path, start + first, count - first, "bgr24")):
            if i == index - first:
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
            if count - first > 1 and not cv2.imwrite(
                str(Path(folder) / f"{i:06}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 98]
            ):
                raise OSError("Cannot prepare tracking frame.")
        if count - first == 1:
            masks = (seed,)
        else:
            seq = predictors.tracker(model).track(folder, seed, start_frame=index - first)
            masks = tuple(mask for _, mask in seq)
        if len(masks) != count - first:
            raise ValueError("Incomplete SAM track.")
        revision = (
            store.storage.load(previous.track).replace_tail(first, enumerate(masks, first))
            if previous
            else MaskRevision(masks)
        )
    track = store.storage.save(revision, source_id=source, start_frame=start, fps=grid.fps)
    recipe = dict(seed_frame=seed_frame, box=box, positive=positive, negative=negative, model=model)
    if ranked:
        recipe["ranked"] = True
    if previous:
        recipe["source_version"] = previous.version
    result = store.register(mask_id, track, "sam2", recipe)
    return {"mask_id": mask_id, **result.model_dump(mode="json")}


def correct(ws, mask_id, frame, box, positive, negative, model, version, *, ranked=False):
    """Keep earlier masks intact when prompting a replacement at an absolute frame."""
    store = registry(ws)
    record = MaskRegistry(masks=store.list_masks()).get(mask_id)
    number = record.active_version if version is None else version
    track = record.resolve(number)
    entry = next(v for v in record.versions if v.version == number)
    return segment(
        ws,
        track.source_id,
        mask_id,
        track.start_frame,
        track.frame_count,
        frame,
        box,
        positive,
        negative,
        model,
        entry,
        ranked=ranked,
    )


def inspect_frame(ws, mask_id, frame, version):
    """Return a grayscale PNG and a tinted preview over source pixels."""
    store = registry(ws)
    track = store.resolve(mask_id, version)
    mask = store.storage.read_frame(track, frame)
    path = ws.video(track.source_id, allow_generated=True)
    image = next(_frames(path, frame, 1, "bgr24"))
    weight = mask[..., None].astype(np.float32) / 510
    preview = image * (1 - weight) + weight * np.array([240, 200, 12])
    return [cv2.imencode(".png", item)[1].tobytes() for item in (mask, preview.astype(np.uint8))]


def inspect_sequence(ws, mask_id, version=None, compare_to=None, frames=None, count=5, video=None):
    """Review up to eight absolute frame indices from a single registry snapshot."""

    store = registry(ws)
    item = MaskRegistry(masks=store.list_masks()).get(mask_id)
    number = item.active_version if version is None else version
    track = item.resolve(number)
    if video is not None and ws.video(video, allow_generated=True) != ws.video(track.source_id, allow_generated=True):
        raise ValueError("The selected mask version belongs to a different video.")
    prior = item.resolve(compare_to) if compare_to is not None else None
    if prior:
        prior.validate_compatibility(
            source_id=track.source_id,
            width=track.width,
            height=track.height,
            fps=Fraction(track.fps_num, track.fps_den),
            total_frames=track.start_frame + track.frame_count,
        )
        if (prior.start_frame, prior.frame_count) != (track.start_frame, track.frame_count):
            raise ValueError("Versions must cover identical intervals.")
    if not 1 <= count <= 8:
        raise ValueError("Choose 1 to 8 frames.")
    if frames is None:
        indices = select_frames(
            store.storage.iter_frames(track),
            count,
            comparison=store.storage.iter_frames(prior) if prior else None,
        )
        chosen = [track.start_frame + i for i in indices]
    else:
        if not 1 <= len(frames) <= 8 or len(set(frames)) != len(frames):
            raise ValueError("Supply 1 to 8 distinct absolute frames.")
        for index in frames:
            track.frame_at(index)
        chosen = sorted(frames)
    path = ws.video(track.source_id, allow_generated=True)
    columns, stats = [], []
    for i, image in enumerate(_frames(path, chosen[0], chosen[-1] - chosen[0] + 1, "bgr24"), chosen[0]):
        if i not in chosen:
            continue
        mask = store.storage.read_frame(track, i)
        before = store.storage.read_frame(prior, i) if prior else None
        column, info = review_column(image, mask, i, number, before, compare_to)
        holes = enclosed_areas(mask)
        if holes.size:
            info["enclosed_gaps"] = dict(count=int(holes.size), min_px=int(holes.min()), max_px=int(holes.max()))
        columns.append(column)
        stats.append(info)
    ok, encoded = cv2.imencode(".jpg", np.hstack(columns), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not encode mask review.")
    return {
        "mask_id": mask_id,
        "version": number,
        "compare_to": compare_to,
        "selection": "change and coverage" if frames is None else "explicit",
        "frames": stats,
    }, encoded.tobytes()
