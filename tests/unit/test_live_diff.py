import numpy as np

from clipflow.live.version_changes import differing


def _video(seconds, rate=12.0, changed=(), value=200):
    times = np.arange(0, seconds, 1 / rate)
    pictures = np.full((len(times), 36, 64), 40, np.uint8)
    for start, end in changed:
        pictures[(times >= start) & (times < end), :18, :] = value  # Top half repainted.
    return times, pictures


def test_a_repainted_moment_is_one_span_with_its_share():
    found = differing(_video(3), _video(3, changed=[(1.0, 1.5)]))
    assert len(found) == 1
    assert abs(found[0]["start"] - 1.0) < 0.1 and abs(found[0]["end"] - 1.5) < 0.1
    assert found[0]["text"] == "picture differs, up to 50% of the frame"
