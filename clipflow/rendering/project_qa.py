"""Inspect decoded output and report evidence on the preview frame axis."""

from contextlib import closing

from clipflow.rendering.audio_timeline import measure_mix
from clipflow.rendering.frame_decoder import decode_frames
from clipflow.rendering.source_clock import SourceVideoClock


def _small(frame):
    return frame.reformat(width=96, height=54, format="gray").to_ndarray().astype("float32")


def _match(image, clip, clocks):
    name = clip.asset_path
    if name not in clocks:
        clocks[name] = SourceVideoClock.from_source(name)
    at = clip.source_start
    candidates = []
    with closing(decode_frames(name, max(0, at - 0.08), at + 0.08, clocks[name])) as frames:
        for item in frames:
            candidates.append((float(abs(_small(item.frame) - image).mean()), item.timestamp))
    candidates.sort()
    if len(candidates) < 2:
        return {"status": "insufficient"}
    (error, pts), (second, _) = candidates[:2]
    distinct = error <= 6 and second - error > 1
    return dict(
        status="estimated" if distinct else "ambiguous",
        source_pts=pts if distinct else None,
        delta_ms=1000 * (pts - at) if distinct else None,
        mae=error,
        margin=second - error,
    )


def inspect_output(path, start, end, fps, anchors):
    """Return advisory black and still intervals and conservative first-frame matches."""
    import av

    intervals, matches, clocks = [], [], {}
    active = {}
    previous = None
    count = 0
    max_clock_error = 0.0

    def track(kind, present, first, stop, minimum):
        if present:
            active.setdefault(kind, first)
        elif kind in active:
            left = active.pop(kind)
            if stop - left >= minimum:
                intervals.append(dict(kind=kind, start=left, end=stop))

    with av.open(str(path)) as container:
        audio = container.streams.audio[0]
        seconds = float(audio.duration * audio.time_base) if audio.duration is not None else None
        for frame in container.decode(video=0):
            max_clock_error = max(max_clock_error, abs(frame.time - count / fps))
            i = start + count
            image = _small(frame)
            track("black", image.mean() < 4, i, i, 2)
            track(
                "still",
                previous is not None and abs(image - previous).mean() < 0.3,
                i - 1,
                i,
                max(2, round(fps / 2)),
            )
            if i in anchors:
                index, clip = anchors[i]
                matches.append(dict(frame=i, clip=index, **_match(image, clip, clocks)))
            previous = image
            count += 1
    for kind in list(active):
        track(kind, False, 0, start + count, 2 if kind == "black" else max(2, round(fps / 2)))
    levels = measure_mix(path)
    return dict(
        frames=count,
        expected=end - start,
        audio_seconds=seconds,
        max_pts_error_ms=max_clock_error * 1000,
        clock_ok=count == end - start
        and max_clock_error < 0.5 / fps
        and seconds is not None
        and abs(seconds - count / fps) <= 1 / fps,
        intervals=intervals,
        anchors=matches,
        audio=levels,
        over_zero_dbtp=(levels["peak_dbtp"] or -999) > 0,
    )
