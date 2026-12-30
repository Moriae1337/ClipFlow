import pytest

from clipflow.core.contracts.effects.compositing import Opacity


@pytest.mark.parametrize("bad", [2, -0.1, float("nan")])
def test_constant_opacity_checks_progress(bad):
    with pytest.raises(ValueError, match="Progress"):
        Opacity().sample(bad)
