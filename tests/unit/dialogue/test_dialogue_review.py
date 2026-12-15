import pytest

from clipflow.application.editing.dialogue_review import requires_isolation_review


@pytest.mark.parametrize(
    ("has_dialogue", "has_background_noise", "isolation_compared", "expected"),
    [
        pytest.param(True, False, False, False, id="clean-dialogue"),
        pytest.param(True, True, False, True, id="noisy-dialogue"),
        pytest.param(True, True, True, False, id="noisy-shout-already-compared"),
        pytest.param(False, True, False, False, id="background-only"),
        pytest.param(False, False, False, False, id="silence"),
        pytest.param(False, False, True, False, id="silence-after-comparison"),
        pytest.param(False, True, True, False, id="background-already-compared"),
        pytest.param(True, False, True, False, id="clean-dialogue-already-compared"),
    ],
)
def test_requires_isolation_review(has_dialogue, has_background_noise, isolation_compared, expected):
    assert requires_isolation_review(has_dialogue, has_background_noise, isolation_compared) is expected
