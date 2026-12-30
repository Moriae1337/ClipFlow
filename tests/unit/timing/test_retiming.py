"""Check playback duration validation."""

import pytest

from clipflow.core.contracts.retiming import playback_duration


def test_invalid_playback_values():
    with pytest.raises(ValueError):
        playback_duration(2.0, float("nan"))
    with pytest.raises(ValueError):
        playback_duration(float("nan"))
