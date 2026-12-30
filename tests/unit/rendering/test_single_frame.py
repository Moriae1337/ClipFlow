"""One-line effects for scripts that draw their own frames."""

import numpy as np
import pytest

from clipflow.sdk import effect, effect_index

PICTURE = np.random.default_rng(3).integers(0, 256, (48, 64, 3), np.uint8)


def test_index_lists_every_effect_as_a_working_call():
    index = effect_index()
    calls = [line for line in index.splitlines() if not line.startswith("#")]
    names = [line.partition("(")[0] for line in calls]
    assert all(" - " in line for line in calls)
    assert {"grain", "flash", "zoom_blur", "look", "camera_shake"} <= set(names)
    assert len(index) < 10_000  # An agent reads it once instead of the code.
    for name in set(names) - {"pixel_code"}:
        result = effect(PICTURE, name, frame=1, frame_count=4)
        assert result.shape == PICTURE.shape and result.dtype == np.uint8


def test_effect_follows_frame_mask_and_channel_order():
    blue = np.full((48, 64, 3), (200, 40, 40), np.uint8)
    red = effect(blue, "flash", tint="#FF0000")
    assert np.all(red == (0, 0, 255))
    assert effect(blue, "grade", saturation=0.0).std(axis=2).max() < 1
    grain = [effect(blue, "grain", amount=0.05, frame=n) for n in (0, 1, 1)]
    assert (grain[0] != grain[1]).any() and np.array_equal(grain[1], grain[2])
    mask = np.zeros((48, 64), np.uint8)
    mask[:, 32:] = 255
    half = effect(blue, "flash", tint="#FF0000", mask=mask)
    assert np.array_equal(half[:, :32], blue[:, :32]) and np.array_equal(half[:, 32:], red[:, 32:])
    assert np.array_equal(effect(PICTURE, "flash", mix=0), PICTURE)


@pytest.mark.parametrize(("kind", "options", "message"), [
    ("nope", {}, "effect_index"), ("flash", {"size": 3}, "flash: size"), ("zoom_blur", {"amount": 9}, "amount must stay"),
])
def test_wrong_calls_say_what_to_fix(kind, options, message):
    with pytest.raises(ValueError, match=message):
        effect(PICTURE, kind, **options)
