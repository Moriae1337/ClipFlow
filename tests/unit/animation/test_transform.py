import pytest

from clipflow.core.contracts.effects.transform import Transform2D


@pytest.mark.parametrize("progress", [1.1])
def test_static_transform_checks_progress(progress):
    with pytest.raises(ValueError, match="Progress"):
        Transform2D().sample(progress, width=640, height=360)
