"""Create and revise workspace masks on an explicit video frame grid."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import av
import cv2
import numpy as np

from clipflow.application.editing.mask_registry import MaskRegistryStore
from clipflow.contracts.mask_registry import MaskRegistry
from clipflow.rendering.overlay_sources import base_composition
from clipflow.segmentation.revisions import MaskRevision

_sam_lock = Lock()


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


def segment(ws, video, mask_id, start, count, seed_frame, box, positive, negative, model, previous=None):
    """Track from a prompt or replace only the tail of an existing revision."""
    from clipflow.segmentation.sam2_backend import SamSegmenter
    from clipflow.segmentation.sam2_video import SamVideoTracker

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
    with _sam_lock, TemporaryDirectory() as folder:
        first = index if previous else 0
        for i, frame in enumerate(_frames(path, start + first, count - first, "bgr24")):
            if i == index - first:
                seed = SamSegmenter(model).segment(
                    frame, box, positive=tuple(positive), negative=tuple(negative)
                )
                if not seed.any():
                    raise ValueError("Empty prediction. Revise the box or points.")
            if not cv2.imwrite(str(Path(folder) / f"{i:06}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 98]):
                raise OSError("Cannot prepare tracking frame.")
        if count - first == 1:
            masks = (seed,)
        else:
            seq = SamVideoTracker(model).track(folder, seed, start_frame=index - first)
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
    if previous:
        recipe["source_version"] = previous.version
    result = store.register(mask_id, track, "sam2", recipe)
    return {"mask_id": mask_id, **result.model_dump(mode="json")}


def correct(ws, mask_id, frame, box, positive, negative, model, version):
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
