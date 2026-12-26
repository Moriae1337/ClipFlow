"""Render short RGB comparisons on generated test plates or caller-supplied frames."""

import cv2 as cv
import numpy as np

from clipflow.core.contracts.plan import PlanTransition
from clipflow.picture.effects.programs.program import EffectProgram, render_program
from clipflow.picture.rendering.compositor import render_transition_frame
from clipflow.picture.rendering.raster.draw_temporal import FrameHistory
from clipflow.picture.rendering.raster.matte import matte_frames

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
    effect_graph=dict(
        nodes=[
            dict(kind="apply", id="bend", source="input", effect=dict(kind="twirl")),
            dict(kind="apply", id="edges", source="bend", effect=dict(kind="find_edges")),
            dict(
                kind="merge",
                id="print",
                background="input",
                foreground="edges",
                blend_mode="screen",
                opacity=0.6,
            ),
        ]
    ),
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


def sample(side, frame, width=480, height=270):
    """Draw the reference plate at any size for moving previews; `plate` keeps the cached small one."""
    k = width / W
    y, x = np.mgrid[:height, :width]
    a = np.array([10, 16, 40] if not side else [48, 9, 47])
    b = np.array([26, 132, 159] if not side else [196, 57, 60])
    im = (a + (b - a) * (x / width * 0.52 + y / height * 0.48)[..., None]).astype("uint8")
    tint = (255, 98, 39) if not side else (74, 235, 211)
    thin = max(1, round(k))
    for i in range(-100, 300, 19):
        cv.line(im, (round(i * k), height), (round((i + 58) * k), 0),
                (38, 62, 100) if not side else (126, 42, 68), thin, cv.LINE_AA)
    cv.putText(im, "02" if side else "01", (round(10 * k), round(91 * k)), cv.FONT_HERSHEY_DUPLEX, 2.55 * k,
               (246, 244, 211), round(4 * k), cv.LINE_AA)
    cx = round((110 + 40 * np.sin(frame * 0.31)) * k)
    cy = round((58 + 14 * np.cos(frame * 0.35)) * k)
    cv.circle(im, (cx, cy), round(34 * k), (9, 15, 30), -1, cv.LINE_AA)
    cv.circle(im, (cx, cy), round(31 * k), tint, -1, cv.LINE_AA)
    cv.circle(im, (cx + round(9 * k), cy - round(11 * k)), round(10 * k), (255, 255, 250), -1, cv.LINE_AA)
    for j in range(6):
        row = round((92 + j * 4) * k)
        cv.line(im, (round(163 * k), row), (round(215 * k), row), (253, 247, 240), thin)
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
        **({"after_clip": 0} if card.at_cut else {}),
    )


def rgb(frame):
    """Convert float RGB from 0 to 1 into 8-bit pixels."""
    if not np.isfinite(frame).all():
        raise ValueError("Invalid preview samples")
    return (frame[..., :3].clip(0, 1) * 255).round().astype("uint8")


def compare(config, body, frames, source=None, cut=None, *, workspace=None, fps=None):
    """Render a whole local clock. Flat cuts hold missing handles only for the preview."""
    from clipflow.picture.effects.python.runtime import prepare_python

    if "transition" in body:
        step = PlanTransition.model_validate(body["transition"])
        if workspace is not None:
            prepare_python(workspace, step, fps)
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

        masks = None
        if step.track_matte is not None:
            if step.track_matte.noise is None:
                raise ValueError("Audition requires a self-contained procedural matte.")
            height, width = (H, W) if source is None else source[0].shape[:2]
            masks = matte_frames(step.track_matte, step.duration_frames, width, height)
        for i in range(window.start, window.end):
            matte = next(masks) if masks is not None else None
            yield i, read(int(i >= anchor), i), render_transition_frame(step, window, i, read, matte=matte)
        return
    program = EffectProgram.model_validate(
        body.get("program", dict(frames=frames, steps=body.get("effects", [config])))
    )
    if workspace is not None:
        prepare_python(workspace, program, fps)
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
    """Place frames side by side under a title."""
    row = np.hstack(frames)
    strip = cv.copyMakeBorder(row, 30, 0, 0, 0, cv.BORDER_CONSTANT, value=(20, 25, 36))
    cv.putText(strip, title, (8, 20), cv.FONT_HERSHEY_DUPLEX, 0.46, (151, 237, 213), 1, cv.LINE_AA)
    return strip


def jpeg(image):
    """Encode an RGB picture as JPEG."""
    ok, buf = cv.imencode(".jpg", image[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError("Could not encode VFX preview")
    return buf.tobytes()


def contact(tiles):
    """Join labelled strips into one JPEG with two columns."""
    if len(tiles) == 1:
        return jpeg(tiles[0])
    if len(tiles) % 2:
        tiles = [*tiles, np.zeros_like(tiles[0])]
    return jpeg(np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]))


def read_preview_frames(source, start, count):
    """Decode the requested presentation frames on a constant frame rate clock."""
    import av

    with av.open(str(source)) as f:
        stream = f.streams.video[0]
        rate = stream.average_rate
        if not rate or not 1 <= rate <= 240:
            raise ValueError("Expected a constant frame rate video.")
        origin = stream.start_time or 0
        if start:
            f.seek(origin + int(start / rate / stream.time_base), stream=stream, backward=True)
        result = []
        for frame in f.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing video timestamp.")
            index = (frame.pts - origin) * stream.time_base * rate
            if index < start - 0.1:
                continue
            if abs(index - start - len(result)) > 0.1:
                raise ValueError("Use a constant-rate export with a continuous frame clock.")
            scale = min(1, 384 / frame.width, 256 / frame.height)
            data = (
                frame.reformat(
                    width=max(2, 2 * int(frame.width * scale / 2)),
                    height=max(2, 2 * int(frame.height * scale / 2)),
                    format="rgba",
                )
                .to_ndarray()
                .astype("f")
                / 255
            )
            data[..., :3] *= data[..., 3:]
            result.append(data)
            if len(result) == count:
                return result, rate
        raise ValueError("Audition extends beyond the video.")
