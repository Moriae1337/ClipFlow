"""Render short RGB comparisons on generated test plates or caller-supplied frames."""

import cv2 as cv
import numpy as np

from clipflow.application.editing.effect_program import EffectProgram, render_program
from clipflow.contracts.plan import PlanTransition
from clipflow.rendering.compositor import render_transition_frame
from clipflow.rendering.temporal import FrameHistory

W, H = 224, 126
STACK = dict(
    blur=dict(sigma=0.025),
    box_blur=dict(radius_x=0.05),
    compound_blur=dict(max_sigma=0.05),
    camera_lens_blur=dict(radius=0.04),
    chromatic_aberration=dict(amount=0.045),
    directional_blur=dict(length=0.13, angle_deg=25),
    camera_shake=dict(amplitude=0.08),
    transform=dict(scale=1.25, rotation_deg=13),
    opacity=dict(value=0.44),
    motion_tile=dict(transform=dict(scale=0.53)),
    mask=dict(shape="ellipse", width=0.78, height=0.85),
    displacement_map=dict(noise={}, amount_x=0.15, amount_y=0.08),
    corner_pin=dict(top_left=dict(x=0.22, y=0.12)),
    mesh_warp=dict(points=[dict(row=2, column=2, dx=0.17)]),
    bezier_warp=dict(top=[dict(x=0, y=0.11), dict(x=0, y=-0.04)]),
    effect_graph=dict(nodes=[dict(kind="apply", id="bend", source="input", effect=dict(kind="twirl"))]),
    rgb_split=dict(params=dict(offset_x=0.035)),
    flash=dict(mix=0.4),
    sharpen=dict(radius=0.02, amount=2),
    zoom_blur=dict(amount=0.23),
    spin_blur=dict(angle_deg=25),
    light_sweep=dict(position=0.52),
    glow=dict(params=dict(hue=16, hue_radius=30, intensity=1, radius=0.08)),
)
ANIM = dict(
    grade=dict(exposure=0.75),
    hue=dict(degrees=90),
    selective=dict(hue=13, radius=45, hue_shift=140),
    grain=dict(amount=0.09, size=2),
)


def plate(side, frame):
    """Draw a repeatable reference with moving geometry and two distinct palettes."""
    y, x = np.mgrid[:H, :W]
    a = np.array([10, 16, 40] if not side else [48, 9, 47])
    b = np.array([26, 132, 159] if not side else [196, 57, 60])
    im = (a + (b - a) * (x / W * 0.52 + y / H * 0.48)[..., None]).astype("uint8")
    tint = (255, 98, 39) if not side else (74, 235, 211)
    for i in range(-100, 300, 19):
        cv.line(im, (i, H), (i + 58, 0), (38, 62, 100) if not side else (126, 42, 68), 1, cv.LINE_AA)
    cv.putText(
        im, "02" if side else "01", (10, 91), cv.FONT_HERSHEY_DUPLEX, 2.55, (246, 244, 211), 4, cv.LINE_AA
    )
    cx = 110 + int(40 * np.sin(frame * 0.31))
    cy = 58 + int(14 * np.cos(frame * 0.35))
    cv.circle(im, (cx, cy), 34, (9, 15, 30), -1, cv.LINE_AA)
    cv.circle(im, (cx, cy), 31, tint, -1, cv.LINE_AA)
    cv.circle(im, (cx + 9, cy - 11), 10, (255, 255, 250), -1, cv.LINE_AA)
    for j in range(6):
        cv.line(im, (163, 92 + j * 4), (215, 92 + j * 4), (253, 247, 240), 1)
    return cv.cvtColor(im, cv.COLOR_RGB2RGBA).astype("f") / 255


def example(card, frames):
    """Return illustrative settings for the matching public data format."""
    if card.route == "stack":
        return dict(effects=[dict(kind=card.key, **STACK.get(card.key, {}))])
    if card.route == "animation":
        return dict(id="sample", kind=card.key, start=0, end=frames, params=ANIM.get(card.key, {}))
    if card.route == "temporal":
        return dict(id="sample", kind=card.key)
    return dict(
        recipe_id=card.key,
        revision=card.revision,
        frames=frames,
        **({"after_clip": 0} if card.route == "transition" else {}),
    )


def rgb(frame):
    if not np.isfinite(frame).all():
        raise ValueError("Invalid preview samples")
    return (frame[..., :3].clip(0, 1) * 255).round().astype("uint8")


def compare(config, body, frames, source=None, cut=None):
    """Render a whole local clock. Flat cuts hold missing handles only for the preview."""
    if "transition" in body:
        step = PlanTransition.model_validate(body["transition"])
        anchor = frames if source is None else cut
        if anchor is None:
            raise ValueError("Pass cut_frame for a transition.")
        if source is None:
            window = step.window(
                left_start=0,
                left_end=frames,
                right_start=frames,
                right_end=2 * frames,
                left_tail=frames,
                right_head=frames,
            )
            read = plate
        else:
            step = step.model_copy(update={"shortage": "hold"})
            window = step.window(left_start=0, left_end=anchor, right_start=anchor, right_end=len(source))

            def read(side, position):
                return source[position]

        for i in range(window.start, window.end):
            yield i, read(int(i >= anchor), i), render_transition_frame(step, window, i, read)
        return
    program = EffectProgram.model_validate(
        body.get("program", dict(frames=frames, steps=body.get("effects", [config])))
    )
    history = FrameHistory(program)
    try:
        for i in range(frames):
            frame = plate(0, i) if source is None else source[i]
            yield i, frame, render_program(frame.copy(), program, i, history=history)
    finally:
        history.close()


def tile(title, config, body, count):
    """Choose a representative frame by comparing each rendered result with bypass."""
    pairs = [(rgb(src), rgb(dst)) for _, src, dst in compare(config, body, count)]
    src, dst = max(pairs, key=lambda p: np.abs(p[0].astype("f") - p[1]).mean())
    return labelled(title, [src, dst])


def labelled(title, frames):
    row = np.hstack(frames)
    strip = cv.copyMakeBorder(row, 30, 0, 0, 0, cv.BORDER_CONSTANT, value=(20, 25, 36))
    cv.putText(strip, title, (8, 20), cv.FONT_HERSHEY_DUPLEX, 0.46, (151, 237, 213), 1, cv.LINE_AA)
    return strip


def jpeg(image):
    ok, buf = cv.imencode(".jpg", image[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError("Could not encode VFX preview")
    return buf.tobytes()


def contact(tiles):
    if len(tiles) == 1:
        return jpeg(tiles[0])
    if len(tiles) % 2:
        tiles = [*tiles, np.zeros_like(tiles[0])]
    return jpeg(np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]))
