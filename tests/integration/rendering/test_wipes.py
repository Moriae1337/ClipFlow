"""Check visible endpoints, directional reveals and seeded coverage."""

import numpy as np

from clipflow.core.contracts.effects.transition import Transition
from clipflow.picture.rendering.raster.draw_transitions import reveal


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
