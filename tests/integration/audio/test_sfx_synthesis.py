"""Check procedural effect bounds, replay and workspace handoff."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.contracts.sfx_synthesis import SfxRecipe
from clipflow.rendering.sfx_synthesis import render_sfx


LIMITS = {"whoosh": 4, "impact": 1, "glitch": 2, "wind": 10, "crackle": 10, "ui_click": 0.2}


@pytest.mark.parametrize("kind,limit", LIMITS.items())
def test_signal_and_bounds(kind, limit):
    for duration, brightness, db in [(0.01, 0, -60), (limit, 1, -3)]:
        recipe = SfxRecipe(kind=kind, duration=duration, brightness=brightness, peak_db=db)
        pcm = render_sfx(recipe)
        assert pcm.dtype == np.int16 and pcm.shape == (round(duration * 48000),)
        assert pcm[0] == pcm[-1] == 0
        assert np.max(np.abs(pcm)) == int(32768 * 10 ** (db / 20)) > 0
        np.testing.assert_array_equal(pcm, render_sfx(recipe))
        for change in (dict(seed=2**32 - 1), dict(brightness=1 - brightness)):
            assert not np.array_equal(pcm, render_sfx(recipe.model_copy(update=change)))
    with pytest.raises(ValidationError):
        SfxRecipe(kind=kind, duration=limit + 0.001)


@pytest.mark.parametrize("invalid", [
    dict(duration=0.009), dict(duration=float("nan")), dict(duration=float("inf")),
    dict(seed=-1), dict(seed=True), dict(seed=2**32), dict(brightness=-0.1),
    dict(brightness=1.01), dict(peak_db=-61), dict(peak_db=0), dict(version="unknown"),
    dict(kind="unknown"), dict(path="elsewhere.wav"),
])
def test_reject_invalid_recipe(invalid):
    with pytest.raises(ValidationError):
        SfxRecipe.model_validate({"kind": "wind", "duration": 1, **invalid})
