"""Provide scoped discovery and non-destructive comparisons of ClipFlow visual treatments."""

from functools import lru_cache
from uuid import uuid4

import numpy as np

from clipflow.application.editing.recipe_registry import visual_recipe
from clipflow.application.editing.vfx_catalog import Card, builtins, rank
from clipflow.application.editing.vfx_preview import (
    compare,
    contact,
    example,
    jpeg,
    labelled,
    plate,
    rgb,
    tile,
)
from clipflow.application.mcp.custom_recipes import list_custom, load_custom
from clipflow.contracts.composition import Composition
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.layer import VisualLayer
from clipflow.contracts.layer_effects import Opacity
from clipflow.rendering.compositor import composite_frame
from clipflow.rendering.overlay_sources import layer_processor


def _registry(ws):
    saved = list_custom(ws)
    cards = [*builtins()]
    for row in saved["recipes"]:
        cards.append(Card(row["id"], "custom", "transition", row["name"], row["frames"], row["revision"]))
    return cards, len(saved["invalid"])


def _expand(ws, card, count):
    args = example(card, count)
    if card.family == "custom":
        body = load_custom(ws, card.key, count, card.revision, 0, False)
    elif card.revision:
        body = visual_recipe(**args)
    else:
        body = {}
    return args, body


@lru_cache(maxsize=160)
def _reference(card):
    if card.route == "blend":
        base, top = plate(0, 3), plate(1, 14)
        mixed = composite_frame([base, top * 0.65], blend_mode=card.title)
        return labelled(card.key, [rgb(base), rgb(mixed)])
    count = min(12, card.frames or 12)
    return tile(card.key, *_expand(None, card, count), count)


def catalog(ws, intent="", category="", page=1, limit=6, used=(), images=True):
    """Return ranked IDs and, optionally, one before/after sheet for this page."""
    cards, invalid = _registry(ws)
    categories = sorted({v for c in cards for v in (c.route, c.family)})
    if category and category not in categories:
        raise ValueError("Choose category from " + ", ".join(categories))
    ranked, mode = rank([c for c in cards if not category or category in (c.family, c.route)], intent, used)
    start = (page - 1) * limit
    items, tiles = [], []
    for card in ranked[start : start + limit]:
        item = dict(id=card.key, route=card.route, family=card.family)
        if card.route == "blend":
            item["needs"] = "overlay.path and optional source_start_seconds, opacity"
        if card.frames:
            item["max_frames"] = card.frames
        if card.family == "custom":
            item["name"] = card.title
        if card.key in used:
            item["used"] = True
        if images:
            if card.family == "custom":
                count = min(12, card.frames)
                tiles.append(tile(card.key[:20], *_expand(ws, card, count), count))
            else:
                tiles.append(_reference(card))
        items.append(item)
    return dict(
        mode=mode,
        items=items,
        total=len(ranked),
        categories=categories,
        invalid_custom=invalid,
        next_page=page + 1 if start + limit < len(ranked) else None,
        next="Call audition with video, start_frame, duration_frames and candidates as IDs. Include cut_frame for transitions.",
        sheets=[contact(tiles)] if tiles else [],
    )


def _read(source, start, count):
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


def _movie(ws, rows, rate):
    """Write a silent comparison with the reference first, without changing project state."""
    import av

    path = ws.create_run("vfx-" + uuid4().hex) / "comparison.mp4"
    with av.open(str(path), "w") as out:
        track = out.add_stream("libx264", rate=rate)
        track.options = {"preset": "veryfast", "crf": "17"}
        track.pix_fmt = "yuv420p"
        for columns in zip(*rows):
            panel = np.vstack(columns)
            if not track.codec_context.is_open:
                track.height, track.width = panel.shape[:2]
            out.mux(track.encode(av.VideoFrame.from_ndarray(panel, format="rgb24")))
        out.mux(track.encode())
    return path.relative_to(ws.root).as_posix()


def _fit(alignment, cut, frames):
    """Limit a transition to visible frames without moving the requested cut."""
    if alignment == "start":
        return frames - cut
    if alignment == "end":
        return cut
    # A centered odd transition uses one extra frame on its incoming side.
    return min(2 * cut + 1, 2 * (frames - cut))


def _blend(ws, video, start, source, rate, card, overlay):
    """Use the composition renderer so the trial and add share sampling and opacity."""
    if overlay is None:
        raise ValueError(
            "Blend candidates need overlay with path and optional source_start_seconds and opacity."
        )
    path = ws.video(overlay.path, allow_generated=True)
    n = len(source)
    height, width = source[0].shape[:2]
    layer = VisualLayer(
        id="blend_trial",
        source_id=path.relative_to(ws.root).as_posix(),
        duration_frames=n,
        source_start_seconds=overlay.source_start_seconds,
        opacity=Opacity(value=overlay.opacity),
        blend_mode=card.title,
    )
    base = VisualLayer(id="base", source_id=video, duration_frames=n)
    plan = Composition(
        id="trial",
        width=width,
        height=height,
        fps_num=rate.numerator,
        fps_den=rate.denominator,
        duration_frames=n,
        layers=(base, layer),
    )
    with layer_processor(plan, {layer.id: path}, 0, n) as (process, warnings):
        output = [rgb(process(frame[..., :3], i)) for i, frame in enumerate(source)]
    settings = dict(
        video=video,
        start_frame=start,
        duration_frames=n,
        layer_id=layer.id,
        blend_mode=card.title,
        **overlay.model_dump(mode="json", exclude_unset=True, exclude={"opacity"}),
        opacity=layer.opacity.model_dump(mode="json", exclude_none=True)["value"],
    )
    return output, dict(
        id=card.key,
        route="blend",
        action="add",
        start_frame=start,
        frames=n,
        settings=settings,
        warnings=warnings,
    )


def audition(
    ws,
    video,
    start_frame,
    duration_frames,
    candidates,
    cut_frame=None,
    images=True,
    movie=False,
    overlay=None,
):
    """Compare one to three treatments on matching frames, leaving the baseline untouched."""
    n = duration_frames
    cut = None if cut_frame is None else cut_frame - start_frame
    if cut_frame is not None and not start_frame < cut_frame < start_frame + n:
        raise ValueError("cut_frame must lie strictly inside the preview.")
    cards = {c.key: c for c in _registry(ws)[0]}
    if overlay is not None and not any(isinstance(k, str) and k.startswith("blend:") for k in candidates):
        raise ValueError("Use overlay with at least one blend: candidate.")
    source, rate = _read(ws.video(video, allow_generated=True), start_frame, n)
    rows = [[rgb(f) for f in source]]
    items = []
    for index, key in enumerate(candidates, 1):
        count = n
        item = {}
        if isinstance(key, dict):
            stack = EffectStack.model_validate(key)
            if not stack.effects:
                raise ValueError("Supply at least one effect.")
            config = stack.model_dump(mode="json", exclude_unset=True)
            body = {}
            item.update(id=f"stack-{index}", route="stack")
        else:
            if key not in cards:
                raise ValueError(f"Unknown VFX ID {key}. Browse catalog first.")
            card = cards[key]
            if card.route == "blend":
                output, item = _blend(ws, video, start_frame, source, rate, card, overlay)
                rows.append(output)
                items.append(item)
                continue
            count = min(n, card.frames or n)
            config, body = _expand(ws, card, count)
            item.update(id=key, route=card.route)
        if "transition" in body:
            if cut is None:
                raise ValueError("Transitions need cut_frame on the absolute video clock.")
            available = _fit(body["transition"]["alignment"], cut, n)
            if available < 3:
                raise ValueError(
                    "Include at least three usable transition frames. Center cut_frame in a wider preview."
                )
            if available < count:
                count = available
                config, body = _expand(ws, card, count)
            if count < n:
                item["fitted_to_frames"] = count
            item["required_at_cut"] = body["required_at_cut"]
            item["preview_handles"] = "hold" if body["transition"]["mode"] == "over" else "none"
            item["timing_warnings"] = body.get("timing_warnings", [])
        output = rows[0].copy()
        for local, _, result in compare(config, body, count, source, cut):
            output[local] = rgb(result)
        item.update(start_frame=start_frame + local - count + 1, frames=count, settings=config)
        rows.append(output)
        items.append(item)
    deltas = np.array(
        [[np.abs(f.astype("f") - src).mean() for src, f in zip(rows[0], row)] for row in rows[1:]]
    )
    for item, diff in zip(items, deltas):
        item["max_rgb_delta"] = round(float(max(diff)), 2)
    samples = sorted({0, n - 1, *[int(i) for i in deltas.argmax(axis=1)]})
    labels = ["Bypass"] + [f"{i}  {r['id'][:32]}" for i, r in enumerate(items, 1)]
    sheets = []
    if images:
        sheets = [
            jpeg(np.vstack([labelled(label, [row[i] for i in samples]) for label, row in zip(labels, rows)]))
        ]
    return dict(
        video=video,
        start_frame=start_frame,
        frames=n,
        fps=float(rate),
        items=items,
        sample_frames=[start_frame + i for i in samples],
        sheets=sheets,
        comparison=_movie(ws, rows, rate) if movie else None,
        note="Silent scaled previews, bypass first. Over transitions hold unseen handles. Check actual handles and replace after_clip=0 at placement. No changes applied.",
    )
