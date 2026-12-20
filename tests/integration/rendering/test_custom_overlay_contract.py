"""Probe the proposed generator boundary using existing ClipFlow graphics operations."""

from fractions import Fraction

import numpy as np
import pytest
from PIL import Image
from pydantic import Field

from clipflow.contracts.composition import Composition
from clipflow.contracts.custom_vfx import GenerateOverlay, VFXContext, VFXParams
from clipflow.contracts.layer import VisualLayer
from clipflow.rendering.custom_vfx import validate_vfx_frame
from clipflow.rendering.overlay_sources import layer_processor
from clipflow.sdk import check_custom_overlay, render_overlay_draft, render_overlay_frame


class Controls(VFXParams):
    opacity: float = Field(default=0.5, ge=0, le=1)


def render(context: VFXContext, params: Controls) -> np.ndarray:
    """Move a translucent red strip across an otherwise empty canvas."""
    pixels = np.zeros((context.height, context.width, 4), np.float32)
    start = int(context.progress * context.width)
    pixels[:, start : start + 4, (0, 3)] = params.opacity
    return pixels


generator: GenerateOverlay[Controls] = render


@pytest.mark.parametrize("count", [1, 4])
def test_overlay_without_input_replays_by_local_index(count):
    settings = Controls.model_validate_json(Controls().model_dump_json())
    ctx = VFXContext(width=32, height=16, frame=count - 1, frame_count=count, fps=24)
    expected = generator(ctx, settings)
    validate_vfx_frame(expected, ctx, "Generated layer")
    generator(ctx.model_copy(update={"frame": 0}), settings)
    np.testing.assert_array_equal(generator(ctx, settings), expected)
    assert np.count_nonzero(expected[..., 3]) == 4 * ctx.height


def test_overlay_round_trip_through_existing_graphics_and_compositor(tmp_path):
    """Catch double premultiplication, lost alpha and frame offsets after MOV encoding."""
    rate = Fraction(24000, 1001)
    frames = []
    for index in range(4):
        ctx = VFXContext(width=32, height=16, frame=index, frame_count=4, fps=float(rate))
        rgba = generator(ctx, Controls())
        validate_vfx_frame(rgba, ctx, "Generated layer")
        frames.append(rgba)

    movie = render_overlay_draft(
        generator, Controls(), tmp_path / "layer.mov", width=32, height=16, fps=rate, frame_count=4
    )
    plan = Composition(
        id="overlay-probe",
        width=32,
        height=16,
        fps_num=rate.numerator,
        fps_den=rate.denominator,
        duration_frames=5,
        layers=(
            VisualLayer(id="base", source_id="base.mp4", duration_frames=5),
            VisualLayer(id="strip", source_id=movie.name, start_frame=1, duration_frames=4),
        ),
    )
    with layer_processor(plan, {"strip": movie}, 0, 5) as (process, _):
        for index in range(5):
            base = np.full((16, 32, 3), index % 2, np.float32)
            actual = process(base, index)
            expected = base
            if index:
                layer = frames[index - 1]
                expected = layer[..., :3] + (1 - layer[..., 3:]) * base
            np.testing.assert_allclose(actual, expected, atol=1 / 255)


def test_single_png_is_straight_and_never_replaces_files(tmp_path):
    path = tmp_path / "nested/strip.png"
    options = dict(width=32, height=16, fps=24, frame_count=1)
    assert render_overlay_draft(generator, Controls(), path, **options) == path
    with Image.open(path) as sample:
        assert sample.getpixel((0, 0)) == (255, 0, 0, 128)
        assert sample.getpixel((8, 0)) == (0, 0, 0, 0)
    with pytest.raises(FileExistsError):
        render_overlay_draft(generator, Controls(), path, **options)


def test_replay_and_mutation_guards():
    class Settings(VFXParams):
        controls: list[int]

    ctx = VFXContext(width=32, height=16, frame=2, frame_count=4, fps=24)
    params = Settings(controls=[1])

    def mutating(context, controls):
        controls.controls.append(2)
        return render(context, Controls())

    with pytest.raises(ValueError, match="mutated"):
        render_overlay_frame(mutating, ctx, params)
    assert params.controls == [1]

    seq = iter([0.0, 0.2, 0.4, 0.6])

    def drifting(context, controls):
        return render(context, Controls(opacity=next(seq)))

    with pytest.raises(ValueError, match="revisiting"):
        check_custom_overlay(drifting, ctx, params)


def test_bad_intermediate_frame_leaves_no_draft(tmp_path):
    def bad(context, params):
        frame = generator(context, params)
        if context.frame == 1:
            frame[0, 0, 0] = np.nan
        return frame

    with pytest.raises(ValueError, match="non-finite"):
        render_overlay_draft(
            bad, Controls(), tmp_path / "bad.mov", width=32, height=16, fps=24, frame_count=5
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "filename,fps,count",
    [
        ("test.mp4", 24, 4),
        ("test.png", 24, 2),
        ("test.mov", 0, 1),
        ("test.mov", True, 1),
        ("test.mov", 24, 0),
        ("test.mov", 241, 1),
    ],
)
def test_invalid_drafts(tmp_path, filename, fps, count):
    with pytest.raises(ValueError):
        render_overlay_draft(
            generator, Controls(), tmp_path / filename, width=32, height=16, fps=fps, frame_count=count
        )
    assert not list(tmp_path.iterdir())


def test_examples_replay_with_visible_motion():
    from examples.overlays.generators import (
        Embers,
        Leak,
        Lines,
        anime_speed_lines,
        cinematic_embers,
        light_leak,
    )

    ctx = VFXContext(width=160, height=90, frame=6, frame_count=24, fps=24)
    for generate, params in [
        (cinematic_embers, Embers()),
        (anime_speed_lines, Lines()),
        (light_leak, Leak()),
    ]:
        a = check_custom_overlay(generate, ctx, params)
        b = render_overlay_frame(generate, ctx.model_copy(update={"frame": 0}), params)
        assert a[..., :3].max() > 0.3
        assert not np.array_equal(a, b)
