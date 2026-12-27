"""Check procedural effect bounds, replay and workspace handoff."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.core.contracts.sound.sfx import SfxRecipe
from clipflow.sound.sfx.sfx_synthesis import render_sfx

LIMITS = {"whoosh": 4, "impact": 1, "glitch": 2, "wind": 10, "crackle": 10, "ui_click": 0.2}


def test_signal_and_bounds(subtests):
    for kind, limit in LIMITS.items():
        with subtests.test(kind=kind):
            _check_signal(kind, limit)


def _check_signal(kind, limit):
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
