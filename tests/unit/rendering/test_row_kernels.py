"""Check CPU bands against full-frame and NumPy results."""

import cv2
import numpy as np
import pytest

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.picture.rendering.pixel import engine
from clipflow.picture.rendering.raster.draw_stylization import _gaussian, _opaque_coverage
from clipflow.picture.rendering.raster.rows import compiled_rows
from clipflow.picture.rendering.raster.stack_cpu import render_stack


@pytest.fixture
def compiled(monkeypatch):
    if pytest.importorskip("numba").config.DISABLE_JIT:
        pytest.skip("Numba compilation is disabled")
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "cpu")


def test_i420_odd_chroma_height(compiled):
    h, w = 258, 260
    raw = np.random.default_rng(9).integers(0, 256, (h * 3 // 2, w), dtype=np.uint8)
    assert compiled_rows(raw) is not None
    np.testing.assert_array_equal(engine._unpack_for_effects(raw, w, h), engine.unpack_i420(raw, w, h))


def test_band_halos_and_palette_normalization(subtests):
    h, w = 257, 259
    rgb = np.random.default_rng(3).random((h, w, 3), dtype=np.float32)
    for sigma in [0.72, 2.88, 8.64, 12.0]:
        with subtests.test(sigma=sigma):
            coverage = cv2.GaussianBlur(np.ones((h, w), np.float32), (0, 0), sigma)
            expected = cv2.GaussianBlur(rgb, (0, 0), sigma) / coverage[..., None]
            np.testing.assert_array_equal(_gaussian(rgb, sigma, _opaque_coverage(h, w, sigma)), expected)
            mono = rgb[..., 0].copy()
            np.testing.assert_array_equal(_gaussian(mono, sigma), cv2.GaussianBlur(mono, (0, 0), sigma))


@pytest.mark.parametrize("space", ["rgb", "bt601", "bt709"])
def test_cpu_bands_match_numpy(compiled, monkeypatch, space, subtests):
    rng = np.random.default_rng(30)
    layer = rng.random((257, 259, 4), dtype=np.float32)
    if space != "rgb":
        layer[..., :3] = rng.integers(16, 236, layer[..., :3].shape)
    for effect in (
        dict(kind="cartoon", levels=9, smooth=0.008, ink=0.7, tint="#F0A10A"),
        dict(kind="find_edges", invert=True, smooth=0),
        dict(kind="edge_glow", radius=0.017),
        dict(kind="emboss", angle_deg=-38, color_mix=0.48),
        dict(kind="pixel_sort", axis="y", invert=True, mix=0.33, threshold=0.2),
        dict(kind="pixel_sort", axis="x", threshold=0),
        dict(kind="grid", angle_deg=19),
        dict(kind="light_leaks", angle_deg=121),
    ):
        with subtests.test(effect=effect):
            _compare_bands(effect, space, layer, monkeypatch)


def _compare_bands(effect, space, layer, monkeypatch):
    layer = layer.copy()
    if effect["kind"] != "grid":
        layer[..., 3] = 1
    layer[..., :3] *= layer[..., 3:]
    layer[:, 6:12] = layer[:, 1:2]
    layer.flags.writeable = False
    stack = EffectStack(effects=[effect])

    def draw():
        return render_stack(
            layer, stack, 0, frame_count=1, yuv=space != "rgb", matrix="bt601" if space == "rgb" else space
        )

    assert compiled_rows(layer) is not None
    actual = draw()
    with monkeypatch.context() as patch:
        patch.setenv("CLIPFLOW_EFFECTS", "off")
        assert compiled_rows(layer) is None
        expected = draw()
    np.testing.assert_array_equal(actual[..., 3], layer[..., 3])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6 if space == "rgb" else 3.1e-5)


def test_translucent_layers_keep_coverage_and_ignore_hidden_color(monkeypatch, subtests):
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "cpu")
    layer = np.random.default_rng(19).random((257, 259, 4), dtype=np.float32)
    layer[:, ::7, 3] = 0
    layer[..., :3] *= layer[..., 3:]
    visible = layer[..., 3] > 0
    hidden = layer.copy()
    hidden[~visible, :3] = 1
    for kind in ["cartoon", "edge_glow", "emboss", "find_edges", "light_leaks", "pixel_sort"]:
        with subtests.test(kind=kind):
            stack = EffectStack(effects=[dict(kind=kind)])
            result = render_stack(layer, stack, 0, frame_count=1)
            np.testing.assert_array_equal(result[..., 3], layer[..., 3])
            changed = render_stack(hidden, stack, 0, frame_count=1)
            np.testing.assert_array_equal(result[visible], changed[visible])


@pytest.mark.parametrize("yuv", [False, True])
def test_fill_premultiplies_varying_coverage(yuv, subtests):
    layer = np.ones((61, 73, 4), np.float32)
    for kind in ["fractal_noise", "turbulent_noise", "checkerboard"]:
        with subtests.test(kind=kind):
            stack = EffectStack(effects=[dict(kind=kind)])
            full = render_stack(layer, stack, 0, frame_count=1, yuv=yuv)
            alpha = np.linspace(0, 1, layer.shape[1], dtype=np.float32)[None, :, None]
            partial = render_stack(layer * alpha, stack, 0, frame_count=1, yuv=yuv)
            np.testing.assert_array_equal(partial, full * alpha)
