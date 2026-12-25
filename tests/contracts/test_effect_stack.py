"""Exercise ordered, tagged, renderer-independent operations."""

import pytest

from clipflow.core.contracts.effects.effect_stack import EffectStack


def test_empty_chain_still_validates():
    assert EffectStack().sample(1, width=1, height=1) == ()
    for invalid in ({"progress": False}, {"width": 0}, {"transform_progress": float("nan")}):
        with pytest.raises(ValueError):
            EffectStack().sample(**{"progress": 0, "height": 1, "width": 1, **invalid})
