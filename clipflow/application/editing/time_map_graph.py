"""Optional English PNG previews for clip-local time maps."""

from io import BytesIO
from math import ceil, isfinite
from typing import Sequence

from clipflow.application.editing.time_map_preview import preview_time_map
from clipflow.contracts.time_map import TimeMap


def render_time_map_png(curve: TimeMap, *, beats: Sequence[float] = ()) -> bytes:
    """Draw speed and source time against the same clip-local timeline.

    :param beats: Beat positions in clip-local seconds within the curve.
    :returns: An RGB PNG without writing files.
    """
    from PIL import Image, ImageDraw, ImageFont

    points = preview_time_map(curve, samples=480)
    first, last = points[0], points[-1]
    if any(type(t) not in (int, float) or not isfinite(t) or not first.at <= t <= last.at for t in beats):
        raise ValueError("Beats must be finite times within the clip.")
    top = max(1, ceil(max(max(p.incoming_speed, p.outgoing_speed) for p in points) * 2) / 2)
    canvas = Image.new("RGB", (1120, 660), "#101722")
    draw = ImageDraw.Draw(canvas)
    mint, blue, gold = "#73e4c0", "#89b5ff", "#ffc76b"
    light, muted, grid = "#edf2fc", "#acbbd1", "#2a394e"

    def font(size):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    small, label, title = font(16), font(19), font(26)

    def x(t):
        return round(116 + 946 * (t - first.at) / (last.at - first.at))

    def speed(v):
        return round(302 - 164 * v / top)

    def source(v):
        return round(554 - 164 * (v - first.source) / (last.source - first.source))

    draw.text((42, 24), "ClipFlow   /   Time Remap", light, font=title)
    draw.text(
        (1062, 40),
        f"{last.at - first.at:.3f} s    /    {len(curve.keyframes)} keys",
        muted,
        font=label,
        anchor="rm",
    )
    draw.line((42, 71, 1078, 71), grid)
    draw.text((42, 91), "Playback speed", mint, font=label)
    draw.text((42, 343), "Source time (s)", blue, font=label)
    if beats:
        draw.text((1062, 91), "Beat markers", gold, font=small, anchor="ra")
    for i in range(5):
        f = i / 4
        t = first.at + (last.at - first.at) * f
        draw.line((x(t), 138, x(t), 302), grid)
        draw.line((x(t), 390, x(t), 554), grid)
        draw.text((x(t), 573), f"{t:.3f}", muted, font=small, anchor="ma")
        for y, text in (
            (speed(f * top), f"{f * top:.2f}x"),
            (554 - i * 41, f"{first.source + (last.source - first.source) * f:.3f}"),
        ):
            draw.line((116, y, 1062, y), grid)
            draw.text((102, y), text, muted, font=small, anchor="rm")
    draw.text((589, 613), "Clip time (s)", light, font=small, anchor="ma")
    for beat in beats:
        for y in range(132, 556, 12):
            draw.line((x(beat), y, x(beat), y + 6), gold, 2)
    for a, b in zip(points, points[1:]):
        draw.line((x(a.at), speed(a.outgoing_speed), x(b.at), speed(b.incoming_speed)), mint, 3)
        draw.line((x(a.at), source(a.source), x(b.at), source(b.source)), blue, 3)
    keys = {k.at for k in curve.keyframes}
    for p in points:
        if p.at in keys:
            for y, color in (
                (speed(p.incoming_speed), mint),
                (speed(p.outgoing_speed), mint),
                (source(p.source), blue),
            ):
                draw.ellipse((x(p.at) - 6, y - 6, x(p.at) + 6, y + 6), color, "#101722", 2)
    buffer = BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()
