"""Bounded CFR frame windows with context; emit evidence, never artificial scene cuts."""

import json
import math
import os
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Optional, Tuple

import av
import cv2
import numpy as np
import scenedetect
from scenedetect import AdaptiveDetector, FrameTimecode

from clipflow.core import processes
from clipflow.core.contracts.media import (
    WINDOW_ANALYSIS_ALGORITHM,
    CandidateSegment,
    MotionSample,
    SourceAnalysis,
    SourceMotionProfile,
)
from clipflow.source.catalog.catalog_cache import source_signature
from clipflow.source.catalog.catalog_store import payload_identity
from clipflow.source.scenes.motion_analysis import (
    calculate_frame_motion,
    calculate_frame_sharpness,
    read_video_timing,
    release_capture,
)
from clipflow.source.scenes.shot_bounds import DEFAULT_ADAPTIVE_THRESHOLD, MIN_CANDIDATE_DURATION


def probe_frame_rates(path) -> Tuple[Fraction, Optional[Fraction]]:
    """Return the first video stream's base (`r_frame_rate`) and average frame rates.

    Returns:
        An unknown average (`0/0`) is `None`; callers treat it as variable.

    Raises:
        ValueError: No readable video stream or base frame rate.
    """
    result = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    try:
        stream = json.loads(result.stdout)["streams"][0]
        base = Fraction(stream["r_frame_rate"])
        numerator, _, denominator = stream["avg_frame_rate"].partition("/")
        average = Fraction(int(numerator), int(denominator)) if int(denominator or 1) else None
    except (KeyError, IndexError, ValueError, ZeroDivisionError) as error:
        raise ValueError("Missing video frame rate") from error
    if base <= 0:
        raise ValueError("Missing video frame rate")
    return base, average


def normalize_to_cfr(source, directory, source_id: str, fps: Fraction) -> Path:
    """Write once a video-only constant-frame-rate proxy used solely for shot detection.

    Presentation times are kept, so proxy seconds are original-source seconds.

    Args:
        source_id: Content identity of `source`; it names the reusable proxy.

    Raises:
        subprocess.CalledProcessError: Ffmpeg could not decode or encode the source.
    """
    if fps <= 0:
        raise ValueError("Proxy frame rate must be positive")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{source_id[:16]}-cfr-{fps.numerator}-{fps.denominator}.mp4"
    if target.is_file():
        return target
    temporary = target.with_name(target.stem + ".tmp.mp4")
    try:
        processes.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source), "-map", "0:v:0", "-an",
             # Detection reads 320x180 and motion 160x120 frames, so a 360 px proxy loses nothing.
             "-vf", "scale=-2:'min(360,ih)'", "-fps_mode", "cfr", "-r", str(fps),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", str(math.ceil(fps)),
             str(temporary)],
            check=True, capture_output=True, timeout=3600,
        )
        # A crash never leaves a half-written proxy under the reusable name.
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


class VariableFrameRateError(ValueError):
    """The source has no constant frame clock; window analysis needs a CFR proxy."""


def window_recipe():
    """Return every setting and library version that affects shot analysis."""
    return {"algorithm": WINDOW_ANALYSIS_ALGORITHM, "stride": 4, "context_frames_min": 8,
            "context_seconds": 1, "detector_size": [320, 180], "motion_size": [160, 120],
            "yuv420p": "planes-v1", "threshold": DEFAULT_ADAPTIVE_THRESHOLD, "opencv": cv2.__version__,
            "numpy": np.__version__, "scenedetect": scenedetect.__version__}


def window_version():
    """Return the cache version of shot analysis."""
    return WINDOW_ANALYSIS_ALGORITHM + "-" + payload_identity(window_recipe())[:16]


def inspect_frames(path, metadata):
    """Return the frame count and rate of a constant-rate video.

    Raises:
        VariableFrameRateError: If the frame clock does not match the duration.
        ValueError: If the video cannot be opened or has no frame clock.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open source for window planning")
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
        if count < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Missing frame clock")
        if abs(count / fps - metadata["duration_seconds"]) > 1 / fps + .001:
            raise VariableFrameRateError("Ambiguous frame clock; normalize the source to CFR first")
        return count, fps
    finally:
        release_capture(cap)


_YUV_TO_BGR = np.array([[1.1644, 2.0172, 0, -276.4], [1.1644, -0.3918, -0.813, 134.3], [1.1644, 0, 1.596, -224.4]])


def _shrink(frame, size):
    """Return a limited-range YUV 4:2:0 frame as small BGR, resizing before the colour conversion.

    The matrix is BT.601 with the rounding bias of FFmpeg's converter, which OpenCV applies to every
    source, so both readers measure the same picture within a rounding step.
    """
    planes = []
    for index, plane in enumerate(frame.planes):
        width, height = (frame.width, frame.height) if index == 0 else (frame.width // 2, frame.height // 2)
        pixels = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)[:height, :width]
        planes.append(cv2.resize(pixels, size))
    return cv2.transform(cv2.merge(planes), _YUV_TO_BGR)


def _plane_frames(path, start, end, fps, threads):
    """Yield (index, shrink) for a plain 8-bit 4:2:0 source, or None first when OpenCV must read it."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = threads
        origin = (stream.start_time or 0) * stream.time_base
        container.seek(int((max(0, start / fps - .01) + float(origin)) / stream.time_base), stream=stream)
        expected = start
        for frame in container.decode(stream):
            if frame.pts is None:
                raise VariableFrameRateError("Unavailable frame clock; normalize the source first")
            timestamp = float(frame.pts * stream.time_base - origin)
            index = round(timestamp * fps)
            if index < start and expected == start:
                continue
            if expected == start and (frame.format.name != "yuv420p" or frame.color_range == 2 or frame.rotation
                                      or frame.width % 2 or frame.height % 2):
                yield None
                return
            if abs(timestamp - index / fps) > .001:
                raise VariableFrameRateError("Non-CFR frame clock; normalize the source first")
            if index != expected:
                raise ValueError("Incomplete window decode")
            yield index, partial(_shrink, frame)
            expected += 1
            if expected == end:
                return
    raise ValueError("Incomplete window decode")


def _capture_frames(path, start, end, fps):
    """Yield (index, shrink) through OpenCV, which converts every full-size frame."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open window source")
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != start:
            raise ValueError("Decoder could not seek to window context")
        # Only resized copies survive an iteration, so OpenCV can reuse the full-size buffer.
        frame = None
        for index in range(start, end):
            ok, frame = cap.read() if frame is None else cap.read(frame)
            if not ok:
                raise ValueError("Incomplete window decode")
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or abs(timestamp - index / fps) > .001:
                raise VariableFrameRateError("Non-CFR or unavailable frame clock; normalize the source first")
            yield index, partial(cv2.resize, frame)
    finally:
        release_capture(cap)


def _window_frames(job, start, end):
    frames = _plane_frames(job["path"], start, end, job["fps"], job.get("plane_threads", 1))
    with closing(frames):
        for item in frames:
            if item is None:
                break
            yield item
        else:
            return
    yield from _capture_frames(job["path"], start, end, job["fps"])


def analyze_window(job):
    """Find cuts and sample motion in one range of frames."""
    started = perf_counter()
    path, start, end, fps = job["path"], job["start_frame"], job["end_frame"], job["fps"]
    if source_signature(path) != job["signature"]:
        raise ValueError("Source changed before window analysis")
    context = max(8, math.ceil(fps))
    read_start, read_end = max(0, start - context), min(job["frame_count"], end + context)
    detector = AdaptiveDetector(adaptive_threshold=DEFAULT_ADAPTIVE_THRESHOLD,
                                min_scene_len=1, window_width=2, min_content_val=15)
    modern_clock = not scenedetect.__version__.startswith("0.6.")
    cuts, samples, previous = [], [], None
    with closing(_window_frames(job, read_start, read_end)) as frames:
        for frame_index, shrink in frames:
            stamp = FrameTimecode(frame_index, fps) if modern_clock else frame_index
            found = detector.process_frame(stamp, shrink((320, 180)))
            for cut in found:
                cut_frame = int(getattr(cut, "frame_num", cut))
                if max(1, start) <= cut_frame < end:
                    cuts.append(cut_frame)
            if frame_index % 4 == 0:
                gray = cv2.cvtColor(shrink((160, 120)), cv2.COLOR_BGR2GRAY)
                motion = calculate_frame_motion(previous, gray) if previous is not None else None
                if start <= frame_index < end:
                    samples.append([frame_index, motion, calculate_frame_sharpness(gray)])
                previous = gray
    if source_signature(path) != job["signature"]:
        raise ValueError("Source changed during window analysis")
    return {"start_frame": start, "end_frame": end, "fps": fps, "frame_count": job["frame_count"],
            "cuts": sorted(set(cuts)), "samples": samples, "complete": True,
            "decoded_frames": read_end - read_start, "wall_seconds": perf_counter() - started}


def validate_window(job, result):
    """Check that a result covers its whole planned range.

    Raises:
        ValueError: If cuts, samples or the range are invalid.
    """
    if result.get("complete") is not True or any(result.get(k) != job[k] for k in (
        "start_frame", "end_frame", "fps", "frame_count"
    )):
        raise ValueError("Window result does not cover its planned range")
    start, end = job["start_frame"], job["end_frame"]
    cuts, samples = result["cuts"], result["samples"]
    if cuts != sorted(set(cuts)) or any(type(c) is not int or not max(1, start) <= c < end for c in cuts):
        raise ValueError("Invalid window cuts")
    if [s[0] for s in samples] != list(range(((start + 3) // 4) * 4, end, 4)):
        raise ValueError("Incomplete window samples")
    for frame, motion, sharpness in samples:
        values = [sharpness] + ([motion] if motion is not None else [])
        if (motion is None and frame != 0) or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values
        ):
            raise ValueError("Invalid window measurements")


def assemble_windows(path, source_id, results):
    """Stitch owned evidence on the original clock; window edges do not become cuts."""
    expected, cuts, samples = 0, [], []
    fps, count = results[0]["fps"], results[0]["frame_count"]
    for result in results:
        if result["start_frame"] != expected or result["fps"] != fps or result["frame_count"] != count:
            raise ValueError("Window coverage has gaps, overlaps or inconsistent clocks")
        validate_window(result, result)
        expected = result["end_frame"]
        cuts.extend(result["cuts"])
        samples.extend(result["samples"])
    if expected != count:
        raise ValueError("Source window coverage is incomplete")
    candidates, profiles = [], []
    boundaries = [0, *sorted(set(cuts)), count]
    sample_frames = [s[0] for s in samples]
    for start, end in zip(boundaries, boundaries[1:]):
        if (end - start) / fps < MIN_CANDIDATE_DURATION:
            continue
        owned = samples[bisect_left(sample_frames, start):bisect_left(sample_frames, end)]
        # Drop motion across a real shot boundary, while retaining its sharpness observation.
        motion = [s for s in owned if s[1] is not None and s[0] - 4 >= start]
        peak = max(motion, key=lambda s: s[1])[0] / fps if motion else (start + end) / (2 * fps)
        candidates.append(CandidateSegment(
            asset_id=source_id, file_path=str(path), source_start=start / fps, source_end=end / fps,
            motion_score=fmean(s[1] for s in motion) if motion else .5,
            quality_score=fmean(s[2] for s in owned) if owned else .5, peak_motion_time=peak,
        ))
        profiles.append(SourceMotionProfile(start / fps, end / fps, fps,
                        tuple(MotionSample(s[0] / fps, s[1]) for s in motion), True,
                        method="window-global-grid-farneback-step4-v1"))
    if not candidates:
        raise ValueError("No usable candidates in complete source")
    return SourceAnalysis(candidates, profiles, complete=True)


def analyze_source_windows(
    path, source_id, metadata=None, *, window_seconds=60, workers=8
) -> SourceAnalysis:
    """Detect shots in parallel CFR windows and stitch them on the original frame clock.

    Args:
        metadata: Probed media metadata with `duration_seconds`; OpenCV duration when omitted.

    Raises:
        ValueError: Variable frame rate, incomplete decode or a source changed during analysis.
    """
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("Workers must be an integer from 1 to 16")
    if type(window_seconds) not in (int, float) or not math.isfinite(window_seconds) or not 0 < window_seconds <= 600:
        raise ValueError("Window seconds must be finite and between 0 and 600")
    if metadata is None:
        metadata = {"duration_seconds": read_video_timing(str(path)).duration}
    frame_count, fps = inspect_frames(path, metadata)
    size, signature = max(1, round(window_seconds * fps)), source_signature(path)
    jobs = [
        dict(window_id=i, path=str(path), start_frame=start, end_frame=min(frame_count, start + size),
             fps=fps, frame_count=frame_count, signature=signature)
        for i, start in enumerate(range(0, frame_count, size))
    ]
    active = min(workers, len(jobs))
    for job in jobs:
        job["plane_threads"] = max(1, (os.cpu_count() or 1) // active)
    with ThreadPoolExecutor(max_workers=active, thread_name_prefix="clipflow-window") as pool:
        results = list(pool.map(analyze_window, jobs))
    for job, result in zip(jobs, results):
        validate_window(job, result)
    return assemble_windows(path, source_id, results)


# Proxies above this rate only cost decode time; detection needs no finer clock.
MAX_PROXY_FPS = Fraction(60)


def _rebind_to_source(measured: SourceAnalysis, path, duration: float) -> SourceAnalysis:
    """Point proxy shots at the original file and keep every interval inside its duration."""
    candidates, profiles = [], []
    for candidate, profile in zip(measured.candidates, measured.motion_profiles):
        end = min(candidate.source_end, duration)
        if end - candidate.source_start < MIN_CANDIDATE_DURATION:
            continue
        peak = candidate.peak_motion_time
        candidates.append(candidate.model_copy(update=dict(
            file_path=str(path), source_end=end, peak_motion_time=min(peak, end) if peak is not None else None,
        )))
        profiles.append(replace(profile, source_end=end,
                                samples=tuple(s for s in profile.samples if s.time <= end)))
    if not candidates:
        raise ValueError("No usable candidates in complete source")
    return SourceAnalysis(candidates, profiles, complete=measured.complete)


def analyze_source_any_rate(path, source_id, metadata, proxy_dir, *, workers=8) -> SourceAnalysis:
    """Analyze CFR sources directly and VFR sources through a cached CFR proxy on the same time axis.

    Args:
        metadata: Probed metadata of the original with `duration_seconds`.
        proxy_dir: Directory that keeps reusable CFR proxies.
    """
    base, average = probe_frame_rates(path)
    if base == average:
        try:
            return analyze_source_windows(path, source_id, metadata, workers=workers)
        except VariableFrameRateError:
            pass  # Constant-looking metadata, but decoded timestamps were not constant.
    proxy = normalize_to_cfr(path, Path(proxy_dir), source_id, min(base, MAX_PROXY_FPS))
    measured = analyze_source_windows(proxy, source_id, workers=workers)
    return _rebind_to_source(measured, path, float(metadata["duration_seconds"]))
