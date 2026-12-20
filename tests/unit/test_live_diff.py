import numpy as np

from clipflow.application.live_diff import differing


def _video(seconds, rate=12.0, changed=(), value=200):
    times = np.arange(0, seconds, 1 / rate)
    pictures = np.full((len(times), 36, 64), 40, np.uint8)
    for start, end in changed:
        pictures[(times >= start) & (times < end), :18, :] = value  # Top half repainted.
    return times, pictures


def test_same_pictures_have_no_differences():
    assert differing(_video(2), _video(2)) == []


def test_a_repainted_moment_is_one_span_with_its_share():
    found = differing(_video(3), _video(3, changed=[(1.0, 1.5)]))
    assert len(found) == 1
    assert abs(found[0]["start"] - 1.0) < 0.1 and abs(found[0]["end"] - 1.5) < 0.1
    assert found[0]["text"] == "picture differs, up to 50% of the frame"


def test_noise_below_the_pixel_threshold_is_ignored():
    times, pictures = _video(2)
    noisy = np.clip(pictures.astype(int) + np.random.default_rng(1).integers(-10, 10, pictures.shape), 0, 255)
    assert differing((times, pictures), (times, noisy.astype(np.uint8))) == []


def test_length_changes_are_reported_on_the_new_clock():
    longer = differing(_video(1), _video(2))
    assert longer[-1]["action"] == "added" and abs(longer[-1]["start"] - 1.0) < 0.1
    shorter = differing(_video(2), _video(1))
    assert shorter[-1]["action"] == "removed" and "1.00s longer" in shorter[-1]["text"]
