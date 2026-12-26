"""Read how loud a version's sound is, for the seek rail."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    import numpy as np

STEP = 0.01  # Seconds of sound per loudness value.
_LONGEST = 1200  # Seconds of sound worth drawing.


def decoded(sound: Path) -> Iterator[tuple[np.ndarray, int]]:
    """Yield the first audio stream as (channels, samples) blocks with the sample rate, up to 20 minutes."""
    import av
    import numpy as np

    total = 0
    with av.open(str(sound)) as media:
        if not media.streams.audio:
            return
        stream = media.streams.audio[0]
        rate = stream.rate or 44100
        for frame in media.decode(stream):
            data = frame.to_ndarray().astype(np.float32, copy=False)
            if frame.format.is_packed:
                data = data.reshape(-1, len(frame.layout.channels)).T
            yield data, rate
            total += data.shape[-1]
            if total > rate * _LONGEST:
                return


@lru_cache(maxsize=128)
def _measured(path: str, size: int, changed: int) -> np.ndarray:
    import numpy as np

    # Whole seconds align with the 10 ms grid even at rates like 22050 Hz.
    levels, blocks = [], []
    pending = 0
    for data, rate in decoded(Path(path)):
        blocks.append(np.square(data).mean(axis=0))
        pending += data.shape[-1]
        if pending >= rate:
            power = np.concatenate(blocks)
            end = pending - pending % rate
            levels.append(_rms(power[:end], rate))
            blocks = [power[end:]]
            pending -= end
    if pending:
        levels.append(_rms(np.concatenate(blocks), rate))
    if not levels:
        return np.zeros(0, np.float32)
    level = np.concatenate(levels)
    return (level / (float(level.max()) or 1.0)).astype(np.float32)


def _rms(power: np.ndarray, rate: int) -> np.ndarray:
    import numpy as np

    edges = np.arange(0, power.size, STEP * rate).astype(int)
    return np.sqrt(np.add.reduceat(power, edges) / np.diff(np.append(edges, power.size)))


def loudness(sound: Path) -> np.ndarray:
    """Measure RMS every `STEP` seconds as a share of the loudest moment; empty without sound.

    Peaks of a mastered song are all alike, so beats show only in RMS.
    """
    import numpy as np

    try:
        info = sound.stat()
        return _measured(str(sound), info.st_size, info.st_mtime_ns)
    except (OSError, ValueError):
        return np.zeros(0, np.float32)
