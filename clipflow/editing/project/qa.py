"""Check a rendered project and trace its frames back to the source."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction

from clipflow.core import processes
from clipflow.core.contracts.project import ReviewPolicy
from clipflow.picture.rendering.commands import DRAFT_ENCODER, build_preview_command
from clipflow.picture.rendering.frame_decoder import decode_frames
from clipflow.picture.rendering.frame_timeline import SourceVideoClock
from clipflow.picture.rendering.renderer import render_preview
from clipflow.sound.mix.mix_render import measure_mix


def _first(path, clock, requested):
    """Convert encoder provenance to the source's video-relative presentation clock."""
    try:
        with path.open(encoding="ascii") as stats:
            first, index, ticks, unit = stats.readline().split()
        step = Fraction(unit)
        # FFmpeg parses -ss in microseconds and rescales the input offset to stream ticks.
        micros = int(Fraction(clock.seek_timestamp(requested)) * 1_000_000)
        shift = int(abs(micros) / (1_000_000 * step) + Fraction(1, 2))
        absolute = int(ticks) + (shift if micros >= 0 else -shift)
        relative = absolute * step - clock.start_timestamp
        if first != "0" or int(index) < 0 or step <= 0 or relative < 0:
            raise ValueError
    except (OSError, ValueError, ZeroDivisionError):
        return {"status": "unavailable"}
    return {
        "status": "encoder_input",
        "source_pts": float(relative),
        "seek_relative_ticks": int(ticks),
        "absolute_ticks": absolute,
        "time_base": unit,
        "delta_ms": 1000 * (float(relative) - requested),
    }


def trace_block(cut, picture, width, height, fps, encoder=DRAFT_ENCODER):
    """Render one ordinary clip and record the input PTS at its first encoded frame."""
    clip = cut.clips[0]
    clock = SourceVideoClock.from_source(clip.asset_path)
    cmd = build_preview_command(cut, str(picture), {clip.asset_path: clock}, width, height, fps, encoder=encoder)
    stats = picture.with_suffix(".pts")
    cmd.insert(1, "-nostdin")
    cmd[-1:-1] = ["-stats_enc_pre:v", str(stats), "-stats_enc_pre_fmt:v", "{n} {ni} {ptsi} {tbi}"]
    proc = processes.run(cmd, capture_output=True, timeout=1800)
    if proc.returncode:
        if b"stats_enc_pre" not in proc.stderr:
            raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
        render_preview(cut, str(picture), width, height, fps, encoder=encoder)
        return {"status": "unavailable"}
    return _first(stats, clock, clip.source_start)


def _small(frame, scaler=None):
    if scaler is None:
        small = frame.reformat(width=96, height=54, format="gray")
    else:
        small = scaler.reformat(frame, width=96, height=54, format="gray")
    return small.to_ndarray().astype("float32")


def _match(image, clip, clocks, policy=ReviewPolicy()):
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
    distinct = error <= policy.match_mae and second - error > policy.match_margin
    return dict(
        status="estimated" if distinct else "ambiguous",
        source_pts=pts if distinct else None,
        delta_ms=1000 * (pts - at) if distinct else None,
        mae=error,
        margin=second - error,
    )


def inspect_output(path, start, end, fps, anchors, policy=ReviewPolicy()):
    """Return advisory black and still intervals and conservative first-frame matches."""
    import av

    intervals, matches, clocks = [], [], {}
    active = {}
    minimum = {"black": policy.black_frames, "still": max(2, round(fps * policy.still_seconds))}
    previous = None
    count = 0
    max_clock_error = 0.0

    def track(kind, present, first, stop):
        if present:
            active.setdefault(kind, first)
        elif kind in active:
            left = active.pop(kind)
            if stop - left >= minimum[kind]:
                intervals.append(dict(kind=kind, start=left, end=stop))

    # Loudness and source matches read other streams and files, so they run beside the picture pass.
    with ThreadPoolExecutor(6, thread_name_prefix="qa") as pool, av.open(str(path)) as container:
        loudness = pool.submit(measure_mix, path)
        # Decode on every core and reuse the scaling context across the entire preview.
        video = container.streams.video[0]
        video.thread_count = 0
        video.thread_type = "AUTO"
        scaler = av.video.reformatter.VideoReformatter()
        audio = container.streams.audio[0]
        seconds = float(audio.duration * audio.time_base) if audio.duration is not None else None
        for frame in container.decode(video=0):
            max_clock_error = max(max_clock_error, abs(frame.time - count / fps))
            i = start + count
            image = _small(frame, scaler)
            track("black", image.mean() < policy.black_luma, i, i)
            track(
                "still",
                previous is not None and abs(image - previous).mean() < policy.still_mae,
                i - 1,
                i,
            )
            if i in anchors:
                index, clip = anchors[i]
                matches.append((i, index, pool.submit(_match, image, clip, clocks, policy)))
            previous = image
            count += 1
        matches = [dict(frame=i, clip=index, **match.result()) for i, index, match in matches]
        levels = loudness.result()
    for kind in list(active):
        track(kind, False, 0, start + count)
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
