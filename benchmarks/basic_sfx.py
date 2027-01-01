"""Time the basic sounds at their default lengths and optionally write them as WAV files to listen to."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from clipflow import sfx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--save", type=Path, help="New folder for the WAV files")
    options = parser.parse_args()
    print(f"{'sound':10} {'length':>8} {'time':>9}")
    for name, draw in sfx.EXAMPLES.items():
        sound = draw()
        times = []
        for _ in range(options.runs):
            start = perf_counter()
            draw()
            times.append(perf_counter() - start)
        print(f"{name:10} {len(sound) / 48000:6.2f} s {median(times) * 1000:6.1f} ms")
        if options.save:
            sfx.save(options.save / f"{name}.wav", sound)


if __name__ == "__main__":
    main()
