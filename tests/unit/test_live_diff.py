import numpy as np

from clipflow.live.review.version_changes import differing


def _video(changed=()):
    times = np.arange(0, 3, 1 / 12)
    pictures = np.full((len(times), 36, 64), 40, np.uint8)
    for start, end in changed:
        pictures[(times >= start) & (times < end), :18, :] = 200  # Top half repainted.
    return times, pictures


def test_a_repainted_moment_is_one_span_with_its_share():
    found = differing(_video(), _video(changed=[(1.0, 1.5)]))
    assert len(found) == 1
    assert abs(found[0]["start"] - 1.0) < 0.1 and abs(found[0]["end"] - 1.5) < 0.1
    assert found[0]["text"] == "picture differs, up to 50% of the frame"
