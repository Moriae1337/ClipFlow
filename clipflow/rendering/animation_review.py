"""Compare rendered states on identical decoded frames without a temporary video."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from clipflow.animation.model import Animation
from clipflow.rendering.animation import apply_animation
from clipflow.rendering.animation_video import decode_command, preview_stream


def measure(image: np.ndarray) -> dict:
    """Measure normalized BT.709 luma and near-endpoint pixels before encoding."""
    y = image @ np.array([.2126, .7152, .0722], dtype=np.float32)
    return {"mean_luma": float(np.mean(y, dtype=np.float64)),
            "black_pct": float(100 * np.mean(y < .5 / 255)),
            "white_pct": float(100 * np.mean(y > 254.5 / 255)),
            "any_channel_high_pct": float(100 * np.mean(np.max(image, axis=2) > 254.5 / 255))}


def compare(image: np.ndarray, plan: Animation, frame: int, omit: list[str]) -> dict:
    full = apply_animation(image, plan, frame)
    result = {"frame": frame, "source": measure(image), "processed": measure(full),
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
    if not 1 <= len(frames) <= 12 or len(set(frames)) != len(frames):
        raise ValueError("Choose 1 to 12 distinct output frames.")
    if any(type(i) is not int or not 0 <= i < plan.frames for i in frames):
        raise ValueError("Frame outside the animation.")
    if len(omit) > 4 or len(set(omit)) != len(omit) or set(omit) - {e.id for e in plan.effects if e.enabled}:
        raise ValueError("Ablate up to four distinct enabled effect IDs.")
    stream = preview_stream(source)
    width, height = stream["width"], stream["height"]
    size = width * height * 3
    frames = sorted(frames)
    rows = []
    with TemporaryFile() as pixels:
        process = subprocess.run(decode_command(source, plan, frames), stdout=pixels, stderr=subprocess.PIPE,
                                 timeout=180)
        if process.returncode or pixels.tell() != len(frames) * size:
            raise ValueError("Unable to decode selected frames. Check source length and trim. " +
                             process.stderr.decode(errors="replace")[:500])
        pixels.seek(0)
        for frame in frames:
            rgb = np.frombuffer(pixels.read(size), np.uint8).reshape(height, width, 3).astype(np.float32) / 255
            rows.append(compare(rgb, plan, frame, omit))
    return {"frames": rows, "suggested_bypass": [
        {"op": "update", "id": name, "fields": {"enabled": False}} for name in omit],
        "note": "Compare one bypass at a time. Endpoint percentages describe pre-encode pixels, not visual quality."}
