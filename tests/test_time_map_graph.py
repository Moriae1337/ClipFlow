from io import BytesIO

import pytest
from PIL import Image

from clipflow.application.editing.time_map_graph import render_time_map_png
from clipflow.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap


@pytest.mark.parametrize("at", [1, 1.003])
@pytest.mark.parametrize("marker", [True, False])
def test_split_speeds_are_not_connected(at, marker):
    impact = TimeKeyframe(at, 13.25, incoming=TimeHandle(2, 60), outgoing=TimeHandle(0.15, 80))
    curve = TimeMap((TimeKeyframe(0, 12), impact, TimeKeyframe(2, 14)))
    png = render_time_map_png(curve, beats=(at,) if marker else ())
    with Image.open(BytesIO(png)) as image:
        assert image.format == "PNG" and image.size == (1120, 660)
        x = round(116 + 946 * at / 2)
        mint = (115, 228, 192)
        assert image.getpixel((x, 138)) == mint
        assert image.getpixel((x, 290)) == mint
        assert image.getpixel((x, 216)) != mint
        assert (image.getpixel((x, 216)) == (255, 199, 107)) == marker


@pytest.mark.parametrize("beat", [-1, 2.1, float("nan"), float("inf"), True])
def test_invalid_beat(beat):
    curve = TimeMap((TimeKeyframe(0, 12), TimeKeyframe(2, 14)))
    with pytest.raises(ValueError, match="Beats"):
        render_time_map_png(curve, beats=(beat,))
