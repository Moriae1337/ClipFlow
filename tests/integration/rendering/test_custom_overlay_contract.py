"""Probe the proposed generator boundary using existing ClipFlow graphics operations."""


import numpy as np
import pytest
from PIL import Image
from pydantic import Field

from clipflow.core.contracts.effects.custom_vfx import GenerateOverlay, VFXContext, VFXParams
from clipflow.picture.overlays.generator import (
    check_custom_overlay,
    render_overlay_draft,
    render_overlay_frame,
)


class Controls(VFXParams):
    opacity: float = Field(default=0.5, ge=0, le=1)


def render(context: VFXContext, params: Controls) -> np.ndarray:
    """Move a translucent red strip across an otherwise empty canvas."""
    pixels = np.zeros((context.height, context.width, 4), np.float32)
    start = int(context.progress * context.width)
    pixels[:, start : start + 4, (0, 3)] = params.opacity
    return pixels


generator: GenerateOverlay[Controls] = render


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
