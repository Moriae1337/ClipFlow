"""Read how loud a version's sound is, for the seek rail."""

from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np

STEP = 0.01  # Seconds of sound per loudness value.
_LONGEST = 1200  # Seconds of sound worth drawing.


def decoded(sound: Path) -> Iterator[tuple[np.ndarray, int]]:
    """Yield the first audio stream as (channels, samples) blocks with the sample rate, up to 20 minutes."""
    import av

    total = 0
    with av.open(str(sound)) as media:
        if not media.streams.audio:
            return
        stream = media.streams.audio[0]
        rate = stream.rate or 44100
        for frame in media.decode(stream):
            data = frame.to_ndarray().astype(np.float32)
            if frame.format.is_packed:
                data = data.reshape(-1, len(frame.layout.channels)).T
            yield data, rate
            total += data.shape[-1]
            if total > rate * _LONGEST:
                return


@lru_cache(maxsize=128)
def _measured(path: str, size: int, changed: int) -> np.ndarray:
    blocks, rate = [], 44100
    for data, rate in decoded(Path(path)):  # noqa: B007
        blocks.append(np.square(data).mean(axis=0))
    if not blocks:
        return np.zeros(0, np.float32)
    power = np.concatenate(blocks)
    edges = np.arange(0, power.size, STEP * rate).astype(int)
    level = np.sqrt(np.add.reduceat(power, edges) / np.diff(np.append(edges, power.size)))
    return (level / (float(level.max()) or 1.0)).astype(np.float32)


def loudness(sound: Path) -> np.ndarray:
    """Measure RMS every `STEP` seconds as a share of the loudest moment; empty without sound.

    Peaks of a mastered song are all alike, so beats show only in RMS.
    """
    try:
        info = sound.stat()
        return _measured(str(sound), info.st_size, info.st_mtime_ns)
    except (OSError, ValueError):
        return np.zeros(0, np.float32)
