"""Check visible endpoints, directional reveals and seeded coverage."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.transition import Transition
from clipflow.contracts.wipes import WIPE_TYPES
from clipflow.rendering.compositor import render_transition_frame
from clipflow.rendering.stack_cpu import render_stack
from clipflow.rendering.wipes import reveal


@pytest.mark.parametrize("model", WIPE_TYPES)
def test_visible_endpoints_and_order(model):
    op = model()
    step = Transition(after_clip=0, duration_frames=7, mode="over", wipe=op)
    assert Transition.model_validate_json(step.model_dump_json()) == step
    a = np.full((19, 31, 4), 0.5, np.float32)
    np.testing.assert_array_equal(reveal(a, op, 0, 7), 0)
    np.testing.assert_array_equal(reveal(a, op, 6, 7), a)
    np.testing.assert_array_equal(reveal(a, op, 0, 1), a)
    frames = [reveal(a, op, i, 7) for i in range(7)]
    assert np.all(np.diff(frames, axis=0) >= 0)
    assert 0 < frames[3].mean() < 0.5
    np.testing.assert_array_equal(reveal(a, op, 3, 7), frames[3])
    np.testing.assert_array_equal(frames[3][..., 0], frames[3][..., 3])


def test_linear_and_radial_order():
    a = np.ones((4, 4, 4), np.float32)

    def mid(kind, **options):
        op = Transition(
            after_clip=0, duration_frames=3, mode="over", wipe=dict(kind=kind, feather=0, **options)
        ).wipe
        return reveal(a, op, 1, 3)[..., 3]

    right = np.array([[0, 0, 1, 1]] * 4)
    np.testing.assert_array_equal(mid("linear_wipe", reverse=True), right)
    np.testing.assert_array_equal(mid("radial_wipe"), right)
    np.testing.assert_array_equal(mid("venetian_blinds", spacing=0.5), [[1, 0, 1, 0]] * 4)
    np.testing.assert_array_equal(mid("iris_wipe", shape="rectangle"), np.pad(np.ones((2, 2)), 1))


def test_wipe_validation_and_hold():
    args = dict(after_clip=0, duration_frames=3, wipe=dict(kind="block_dissolve", seed=77, columns=4, rows=3))
    with pytest.raises(ValueError, match="over"):
        Transition(**args)
    step = Transition(**args, mode="over", shortage="hold")
    window = step.window(left_start=0, left_end=4, right_start=4, right_end=8)
    a = np.ones((12, 16, 4), np.float32)
    b = a.copy()
    b[..., :3] = 0
    out = render_transition_frame(step, window, 4, lambda index, pos: (a, b)[index])
    np.testing.assert_array_equal(out[..., 3], 1)
    np.testing.assert_array_equal(out[0:4, 0:4, 0], out[0, 0, 0])
    assert not np.array_equal(
        1 - out[..., 0], reveal(a, step.wipe.model_copy(update={"seed": 78}), 1, 3)[..., 0]
    )
    with pytest.raises(ValueError, match="Completion"):
        Transition(
            after_clip=0,
            duration_frames=3,
            mode="over",
            wipe=dict(kind="iris_wipe", completion=dict(keys=[dict(at=0, value=0.5), dict(at=1, value=1)])),
        )


def test_turbulent_fold():
    a = np.full((13, 19, 4), 0.5, np.float32)

    def sample(kind):
        stack = EffectStack(effects=[dict(kind=kind, seed=8, octaves=1)])
        return render_stack(a, stack, 0, frame_count=1)

    turbulent = sample("turbulent_noise")
    np.testing.assert_allclose(turbulent[..., 0], abs(2 * sample("fractal_noise")[..., 0] - 0.5), atol=1e-7)
    np.testing.assert_array_equal(turbulent[..., 3], a[..., 3])
