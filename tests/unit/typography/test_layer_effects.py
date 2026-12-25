import pytest

from clipflow.core.contracts.effects.layer_effects import Opacity


@pytest.mark.parametrize("bad", [2])
def test_constant_opacity_checks_progress(bad):
    with pytest.raises(ValueError, match="Progress"):
        Opacity().sample(bad)
