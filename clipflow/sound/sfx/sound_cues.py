"""Rank local evidence for editorial review without changing a cut."""

import math
import re
from time import monotonic, sleep

import numpy as np

from clipflow.picture.rendering.frame_decoder import decode_frames
from clipflow.picture.rendering.frame_timeline import SourceVideoClock
from clipflow.sound.sfx.registry import LocalSFX, default_libraries


def surrounding_error(residual, area):
    """Measure the ring extending half a box size beyond the fixed rectangle."""
    y, x = area
    dy, dx = max(1, (y.stop - y.start) // 2), max(1, (x.stop - x.start) // 2)
    outer = residual[max(0, y.start - dy) : y.stop + dy, max(0, x.start - dx) : x.stop + dx]
    inner = residual[area]
    count = outer.size - inner.size
    if not count:
        return None
    return float((outer.sum(dtype=np.float64) - inner.sum(dtype=np.float64)) / count)


def review_registration(rows):
    """Flag speed outliers and withhold evidence on weak registration pairs in place."""
    reliable = [r for r in rows if r["registered"]]
    if len(reliable) < 5:
        return
    speeds = np.asarray([r["speed_px_s"] for r in reliable])
    speed = float(np.median(speeds))
    spread = float(np.median(abs(speeds - speed)))
    response = float(np.median([r["translation_response"] for r in reliable]))
    # Keep a one-pixel jitter allowance even when the shot is perfectly stationary.
    limit = speed + max(6 * spread, float(np.median([1 / r["step_s"] for r in reliable])))
    for i, r in enumerate(rows):
        if r["speed_px_s"] > limit:
            r["interpolation_review"] = True
        if r["translation_response"] < response / 3:
            r.update(registered=False, interpolation_review=True, acceleration_px_s2=None)
            if "mouth_activity" in r:
                r["mouth_activity"] = None
            if i + 1 < len(rows):
                rows[i + 1]["acceleration_px_s2"] = None


def review_activity(rows):
    """Reject motion shared with the surrounding area while preserving unknowns."""
    for row in rows:
        if "mouth_activity" not in row:
            continue
        ring = row["surround_mae"]
        if ring is None:
            row["mouth_activity"] = None
        elif row["mouth_activity"] is not None:
            threshold = max(10.0, 2 * row["mae"], 1.5 * ring)
            row.update(activity_threshold=threshold, mouth_activity=row["mouth_mae"] > threshold)


def _libraries(ws, folders):
    return default_libraries(ws) if folders is None else [LocalSFX(ws, folders)]


def index_sfx(ws, folders, action):
    """Manage background indexing for explicitly selected or configured folders."""
    from clipflow.sound.sfx.sound_search import ClapBackend, service

    libraries = _libraries(ws, folders)
    backend = ClapBackend(ws)
    return _joined(libraries, [service(ws).control(local, backend, action) for local in libraries])


def _joined(libraries, reports):
    """Report several folders as one, with the first unfinished state and each folder's own progress."""
    if len(reports) == 1:
        return reports[0]
    lead = next((r for r in reports if r["state"] != "ready"), reports[-1])
    return dict(lead, partial=any(r["partial"] for r in reports), folders=[
        dict(folder=local.folders[0], **{k: r.get(k) for k in ("state", "indexed", "catalog_total", "error")})
        for local, r in zip(libraries, reports)])


def warm_sfx(ws):
    """Restore active scopes and queue configured libraries before the first query."""
    from clipflow.sound.sfx.sound_search import ClapBackend, service

    try:
        backend = ClapBackend(ws)
    except ValueError:
        return
    index = service(ws)
    index.resume(lambda folders: (LocalSFX(ws, folders), backend))
    try:
        libraries = default_libraries(ws)
    except ValueError:
        return
    for local in libraries:
        index.control(local, backend, "warm")


def _wait_for_first_batch(ws, libraries, reports):
    """Share one short wait across empty indexes, polling only until any publishes files."""
    from clipflow.sound.sfx.sound_search import ClapBackend, service

    active = ("queued", "scanning", "indexing")
    pending = [i for i, r in enumerate(reports) if r["state"] in active]
    if not pending:
        return []
    backend = ClapBackend(ws)
    # A cold worker must settle the folder and load CLAP before publishing its first file.
    deadline = monotonic() + 12
    while pending and (remaining := deadline - monotonic()) > 0:
        sleep(min(0.25, remaining))
        for i in pending:
            reports[i].update(service(ws).control(libraries[i], backend, "status"))
        ready = [i for i in pending if reports[i]["indexed"]]
        if ready:
            return ready
        pending = [i for i in pending if reports[i]["state"] in active]
    return []


def rank_sfx(ws, query, folders, limit=5, refresh=False, tags=None):
    """Rank local audio with optional exact tag filters and credit sheet evidence."""
    from clipflow.sound.sfx.metadata import normalize
    from clipflow.sound.sfx.sound_search import search_index

    libraries = _libraries(ws, folders)
    if not re.search(r"[^\W_]", query) or not 1 <= limit <= 10:
        raise ValueError("Use a query and a limit of 1–10.")
    if tags:
        if not isinstance(tags, list) or any(not isinstance(t, str) or not normalize(t) for t in tags):
            raise ValueError("Use non-empty tag names.")
    # Later indexes start even when the project folder already fills the answer.
    reports = [search_index(local, query, limit, refresh, tags) for local in libraries]
    if ws.detached_sfx and not any(r["matched"] for r in reports):
        for i in _wait_for_first_batch(ws, libraries, reports):
            reports[i] = search_index(libraries[i], query, limit, False, tags)
    if len(reports) == 1:
        return reports[0]
    # The user's own sounds lead, and at least half of the answer stays for the shared library.
    own, shared = (r["results"] for r in reports)
    first = own[:max(limit // 2, limit - len(shared))]
    return dict(_joined(libraries, reports), results=first + shared[:limit - len(first)],
                matched=sum(r["matched"] for r in reports), skipped=[row for r in reports for row in r["skipped"]])


def _motion(samples, mouth, adaptive=False):
    import cv2

    rows = []
    previous = velocity = None
    prior = 0.0
    for at, image in samples:
        if previous is not None:
            dt = at - prior
            h, w = image.shape
            (dx, dy), quality = cv2.phaseCorrelate(previous.copy(), image.copy())
            if not all(map(math.isfinite, (dx, dy, quality))) or quality < 0.15:
                dx = dy = 0
                quality = 0
            aligned = cv2.warpAffine(
                previous,
                np.float32([[1, 0, round(dx)], [0, 1, round(dy)]]),
                (w, h),
                borderMode=cv2.BORDER_REFLECT,
            )
            residual = abs(image - aligned)
            error = float(residual.mean())
            uncertain = not quality or error > 32
            v = np.array([dx, dy]) / dt
            accel = (
                float(np.linalg.norm(v - velocity) / dt) if velocity is not None and not uncertain else None
            )
            row = dict(
                at=at,
                dx_px=dx,
                dy_px=dy,
                translation_response=quality,
                mae=error,
                acceleration_px_s2=accel,
                interpolation_review=bool(uncertain or math.hypot(dx, dy) > w / 10),
            )
            if adaptive:
                row.update(registered=not uncertain, speed_px_s=float(np.linalg.norm(v)), step_s=dt)
            if mouth:
                x, y, r, b = mouth
                area = np.s_[int(y * h) : int(b * h), int(x * w) : int(r * w)]
                if not residual[area].size:
                    raise ValueError("Mouth box too small.")
                raw = float(abs(image - previous)[area].mean())
                local = float(residual[area].mean())
                if adaptive:
                    row["surround_mae"] = surrounding_error(residual, area)
                row.update(
                    raw_mouth_mae=raw,
                    mouth_mae=local,
                    mouth_activity=None if uncertain else local > max(10, error * 2),
                )
            rows.append(row)
            velocity = None if uncertain else v
        previous, prior = image, at
    if not rows:
        raise ValueError("Expected at least two frames.")
    if adaptive:
        review_registration(rows)
        review_activity(rows)
    peak = max(
        (r for r in rows if r["acceleration_px_s2"]), key=lambda r: r["acceleration_px_s2"], default=None
    )
    return dict(
        frames=rows,
        contact_review_at=peak["at"] if peak else None,
        note="Peak global acceleration only. Check cuts, contact and speech visually. Motion in proxy pixels.",
    )


def shot_cues(ws, video, start, end, mouth=None, adaptive=False, *, max_width=384):
    """Estimate scene translation and residual motion in an optional normalized mouth rectangle."""
    if not 0 <= start < end or end - start > 10:
        raise ValueError("Use a range of at most 10 seconds.")
    if mouth is not None and not (
        len(mouth) == 4 and 0 <= mouth[0] < mouth[2] <= 1 and 0 <= mouth[1] < mouth[3] <= 1
    ):
        raise ValueError("Supply normalized left, top, right, bottom.")
    name = str(ws.video(video, allow_generated=True))
    clock = SourceVideoClock.from_source(name)

    def samples():
        for item in decode_frames(name, start, end, clock):
            if start <= item.timestamp < end:
                f = item.frame
                w = min(f.width, max_width)
                yield (
                    item.timestamp,
                    f.reformat(width=w, height=max(1, round(w * f.height / f.width)), format="gray")
                    .to_ndarray()
                    .astype("float32"),
                )

    return _motion(samples(), mouth, adaptive)
