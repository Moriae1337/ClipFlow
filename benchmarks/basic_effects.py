"""Time the basic effects per 1080p frame, with all cores and with one as in a parallel render."""

import argparse
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from clipflow import fx

EFFECTS = {
    "transform": lambda image, frame: fx.transform(image, 1.1, 3),
    "shake": lambda image, frame: fx.shake(image, frame),
    "blur": lambda image, frame: fx.blur(image, 0.015),
    "motion_blur": lambda image, frame: fx.motion_blur(image, 0.08, 20),
    "radial_blur": lambda image, frame: fx.radial_blur(image, 0.12),
    "glow": lambda image, frame: fx.glow(image),
    "rgb_split": lambda image, frame: fx.rgb_split(image, 0.008),
    "grade": lambda image, frame: fx.grade(image, 0.2, 1.2, 1.2, 0.2),
    "grain": lambda image, frame: fx.grain(image, frame),
    "displace": lambda image, frame: fx.displace(image, frame),
}


def milliseconds(draw, image: np.ndarray, frames: int) -> float:
    """Return the median time of one frame after a warm-up call."""
    draw(image, 0)
    times = []
    for frame in range(frames):
        start = perf_counter()
        draw(image, frame)
        times.append(perf_counter() - start)
    return median(times) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=20)
    frames = parser.parse_args().frames
    small = np.random.default_rng(1).integers(0, 256, (54, 96, 3), np.uint8)
    image = cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    threads = cv2.getNumThreads()
    print(f"{'effect':12} {'all cores':>10} {'one core':>10}")
    for name, draw in EFFECTS.items():
        cv2.setNumThreads(threads)
        fast = milliseconds(draw, image, frames)
        cv2.setNumThreads(1)
        print(f"{name:12} {fast:7.1f} ms {milliseconds(draw, image, frames):7.1f} ms")


if __name__ == "__main__":
    main()
