"""Bounded CFR frame windows with context; emit evidence, never artificial scene cuts."""

import math
from bisect import bisect_left
from statistics import fmean
from time import perf_counter

import cv2
import numpy as np
import scenedetect
from scenedetect import AdaptiveDetector, FrameTimecode

from clipflow.catalog.cache import source_signature
from clipflow.catalog.payloads import payload_identity
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.source_analysis import MotionSample, SourceAnalysis, SourceMotionProfile
from clipflow.scenes.adapters.analysis import (
    calculate_frame_motion,
    calculate_frame_sharpness,
    release_capture,
)
from clipflow.scenes.settings import DEFAULT_ADAPTIVE_THRESHOLD, MIN_CANDIDATE_DURATION
from clipflow.tracing import annotate_trace, traced


def window_recipe():
    return {"algorithm": "source-window-v1", "stride": 4, "context_frames_min": 8,
            "context_seconds": 1, "detector_size": [320, 180], "motion_size": [160, 120],
            "threshold": DEFAULT_ADAPTIVE_THRESHOLD, "opencv": cv2.__version__,
            "numpy": np.__version__, "scenedetect": scenedetect.__version__}


def window_version():
    return "source-window-v1-" + payload_identity(window_recipe())[:16]


def _open_window_capture(path, decoder_threads=0):
    """Open normally or enforce an explicit per-worker FFmpeg thread budget."""
    if decoder_threads == 0:
        return cv2.VideoCapture(str(path))
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, decoder_threads])
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_N_THREADS) != decoder_threads:
            raise ValueError("Window decoder requires FFmpeg with the requested decoder thread budget")
    except BaseException:
        release_capture(cap)
        raise
    return cap


def inspect_frames(path, metadata, decoder_threads=0):
    cap = _open_window_capture(path, decoder_threads)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open source for window planning")
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
        if count < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Missing frame clock")
        if abs(count / fps - metadata["duration_seconds"]) > 1 / fps + .001:
            raise ValueError("Ambiguous frame clock; normalize the source to CFR first")
        return count, fps
    finally:
        release_capture(cap)


@traced("video.analyze_window")
def analyze_window(job):
    started = perf_counter()
    path, start, end, fps = job["path"], job["start_frame"], job["end_frame"], job["fps"]
    if source_signature(path) != job["signature"]:
        raise ValueError("Source changed before window analysis")
    context = max(8, math.ceil(fps))
    read_start, read_end = max(0, start - context), min(job["frame_count"], end + context)
    detector = AdaptiveDetector(adaptive_threshold=DEFAULT_ADAPTIVE_THRESHOLD,
                                min_scene_len=1, window_width=2, min_content_val=15)
    modern_clock = not scenedetect.__version__.startswith("0.6.")
    cap, cuts, samples, previous = _open_window_capture(path, job.get("decoder_threads", 0)), [], [], None
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open window source")
        if read_start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, read_start)
        if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != read_start:
            raise ValueError("Decoder could not seek to window context")
        for frame_index in range(read_start, read_end):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Incomplete window decode")
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or abs(timestamp - frame_index / fps) > .001:
                raise ValueError("Non-CFR or unavailable frame clock; normalize the source first")
            stamp = FrameTimecode(frame_index, fps) if modern_clock else frame_index
            found = detector.process_frame(stamp, cv2.resize(frame, (320, 180)))
            for cut in found:
                cut_frame = int(getattr(cut, "frame_num", cut))
                if max(1, start) <= cut_frame < end:
                    cuts.append(cut_frame)
            if frame_index % 4 == 0:
                gray = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
                motion = calculate_frame_motion(previous, gray) if previous is not None else None
                if start <= frame_index < end:
                    samples.append([frame_index, motion, calculate_frame_sharpness(gray)])
                previous = gray
    finally:
        release_capture(cap)
    if source_signature(path) != job["signature"]:
        raise ValueError("Source changed during window analysis")
    annotate_trace(resource_lane="cpu", media_seconds=(end - start) / fps, window_id=job["window_id"])
    return {"start_frame": start, "end_frame": end, "fps": fps, "frame_count": job["frame_count"],
            "cuts": sorted(set(cuts)), "samples": samples, "complete": True,
            "decoded_frames": read_end - read_start, "wall_seconds": perf_counter() - started}


def validate_window(job, result):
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
