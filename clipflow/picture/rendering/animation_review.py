"""Compare rendered states on identical decoded frames without a temporary video."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, Callable

import numpy as np

from clipflow.core import processes
from clipflow.core.contracts.animation import Animation
from clipflow.picture.rendering.animation_frames import apply_animation
from clipflow.picture.rendering.animation_video import decode_command, preview_stream


def measure(image: np.ndarray) -> dict:
    """Measure normalized BT.709 luma and near-endpoint pixels before encoding."""
    y = image @ np.array([.2126, .7152, .0722], dtype=np.float32)
    return {"mean_luma": float(np.mean(y, dtype=np.float64)),
            "black_pct": float(100 * np.mean(y < .5 / 255)),
            "white_pct": float(100 * np.mean(y > 254.5 / 255)),
            "any_channel_high_pct": float(100 * np.mean(np.max(image, axis=2) > 254.5 / 255))}


def compare(image: np.ndarray, plan: Animation, frame: int, omit: list[str]) -> dict:
    """Measure one frame before and after the effects, and without each effect in `omit`."""
    full = apply_animation(image, plan, frame)
    result: dict[str, Any] = {"frame": frame, "source": measure(image), "processed": measure(full),
              "mean_abs_change": float(np.mean(abs(image - full))),
              "active": [row["id"] for row in plan.sample(frame)], "ablations": []}
    for name in omit:
        effects = tuple(e for e in plan.effects if e.id != name)
        variant = apply_animation(image, plan.model_copy(update={"effects": effects}), frame)
        metrics = measure(variant)
        result["ablations"].append({"without": name, "metrics": metrics,
                                    "white_delta_pp": result["processed"]["white_pct"] - metrics["white_pct"],
                                    "black_delta_pp": result["processed"]["black_pct"] - metrics["black_pct"],
                                    "mean_abs_change": float(np.mean(abs(full - variant)))})
    return result


def review(source: Path, plan: Animation, frames: list[int], omit: list[str]) -> dict:
    """Measure full and leave-one-out results at distinct frame indices."""
    _check_frames(plan, frames)
    if len(omit) > 4 or len(set(omit)) != len(omit) or set(omit) - {e.id for e in plan.effects if e.enabled}:
        raise ValueError("Ablate up to four distinct enabled effect IDs.")
    rows = _decode_rows(source, plan, frames, lambda rgb, frame: compare(rgb, plan, frame, omit))
    return {"frames": rows, "suggested_bypass": [
        {"op": "update", "id": name, "fields": {"enabled": False}} for name in omit],
        "note": "Compare one bypass at a time. Endpoint percentages describe pre-encode pixels, not visual quality."}


def _check_frames(plan: Animation, frames: list[int]) -> None:
    if not 1 <= len(frames) <= 12 or len(set(frames)) != len(frames):
        raise ValueError("Choose 1 to 12 distinct output frames.")
    if any(type(i) is not int or not 0 <= i < plan.frames for i in frames):
        raise ValueError("Frame outside the animation.")


def review_frames(
    source: Path, plan: Animation, frames: list[int], compare_frame: Callable[[np.ndarray, int], dict]
) -> list[dict]:
    """Use the same validated sparse decode clock for mixed programs."""
    _check_frames(plan, frames)
    return _decode_rows(source, plan, frames, compare_frame)


def _decode_rows(
    source: Path, plan: Animation, frames: list[int], compare_frame: Callable[[np.ndarray, int], dict]
) -> list[dict]:
    stream = preview_stream(source)
    width, height = stream["width"], stream["height"]
    size = width * height * 3
    frames = sorted(frames)
    rows = []
    with TemporaryFile() as pixels:
        process = processes.run(decode_command(source, plan, frames), stdout=pixels, stderr=subprocess.PIPE,
                                 timeout=180)
        if process.returncode or pixels.tell() != len(frames) * size:
            raise ValueError("Unable to decode selected frames. Check source length and trim. " +
                             process.stderr.decode(errors="replace")[:500])
        pixels.seek(0)
        for frame in frames:
            rgb = np.frombuffer(pixels.read(size), np.uint8).reshape(height, width, 3).astype(np.float32) / 255
            rows.append(compare_frame(rgb, frame))
    return rows


def review_sequence(
    source: Path, plan: Animation, frames: list[int], required: set[int], compare_frame: Callable
) -> list[dict]:
    """Stream warm-up frames in order, reporting only requested outputs."""
    _check_frames(plan, frames)
    if not set(frames) <= required or min(required) < 0 or max(required) >= plan.frames:
        raise ValueError("Invalid review dependencies.")
    stream = preview_stream(source)
    w, h = stream["width"], stream["height"]
    size = w * h * 3
    rows = []
    # Coalesce all dependencies preceding each requested frame into one decode interval.
    selected = sorted(required)
    ranges = []
    begin = selected[0]
    for i, frame in enumerate(selected):
        if frame in frames:
            ranges.append((begin, frame))
            if i + 1 < len(selected):
                begin = selected[i + 1]
    with TemporaryFile() as log:
        process: Any = processes.popen(
            decode_command(source, plan, ranges=ranges), stdout=subprocess.PIPE, stderr=log
        )
        try:
            for start, end in ranges:
                for frame in range(start, end + 1):
                    data = process.stdout.read(size)
                    if len(data) != size:
                        raise ValueError("Source ended during temporal review.")
                    if frame in required:
                        rgb = np.frombuffer(data, np.uint8).reshape(h, w, 3).astype(np.float32) / 255
                        row = compare_frame(rgb, frame)
                        if frame in frames:
                            rows.append(row)
            if process.wait(timeout=60):
                raise ValueError("Unable to decode temporal review.")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
    return rows
