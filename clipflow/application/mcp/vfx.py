"""Provide scoped discovery and non-destructive comparisons of ClipFlow visual treatments."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from clipflow.application.editing.recipe_registry import canonical_recipe_id, expand_recipe, visual_recipe
from clipflow.application.editing.vfx_catalog import Card, builtins, rank
from clipflow.application.editing.vfx_preview import (
    H,
    W,
    compare,
    contact,
    example,
    jpeg,
    labelled,
    plate,
    read_preview_frames,
    rgb,
    tile,
)
from clipflow.application.mcp import python_vfx, visual_assets
from clipflow.application.mcp.custom_recipes import Snapshot, detached_body, list_custom, load_custom
from clipflow.application.mcp.local_overlays import inspect_overlay
from clipflow.application.mcp.visual_checks import draft_check
from clipflow.contracts.composition import Composition
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.layer import VisualLayer
from clipflow.contracts.layer_effects import Opacity
from clipflow.contracts.plan import PlanTransition
from clipflow.contracts.vfx_usage import VFXUsage
from clipflow.contracts.visual_recipe import TimedRecipe
from clipflow.rendering.compositor import composite_frame
from clipflow.rendering.overlay_sources import layer_processor


def _registry(ws):
    saved = list_custom(ws, include_usage=True)
    cards = [*builtins()]
    for row in saved["recipes"]:
        cards.append(
            Card(
                row["id"],
                "custom",
                "transition",
                row["name"],
                row["frames"],
                row["revision"],
                row.get("description", ""),
                tuple(row.get("tags", ())),
                usage=row["usage"],
                identity=row["identity"],
                scope=row.get("scope", "project"),
            )
        )
    packages, invalid = python_vfx.packages(ws)
    cards.extend(packages.values())
    return cards, len(saved["invalid"]) + invalid


def _expand(ws, card, count, *, shot=False):
    args = example(card, count)
    standalone = shot and card.at_cut and "shot" in card.usage.placements
    if standalone:
        args.pop("after_clip")
        args["as_stack"] = True
    if card.family == "custom":
        body = load_custom(ws, card.key, count, card.revision, args.get("after_clip"), standalone)
    elif card.revision:
        body = visual_recipe(**args)
    else:
        body = {}
    if standalone:
        return body["stack"], {}
    return args, body


@lru_cache(maxsize=160)
def _reference(card, shot=False):
    if card.route == "blend":
        base, top = plate(0, 3), plate(1, 14)
        mixed = composite_frame([base, top * 0.65], blend_mode=card.title)
        return labelled(card.key, [rgb(base), rgb(mixed)])
    count = min(12, card.frames or 12)
    return tile(card.key, *_expand(None, card, count, shot=shot), count)


def preview(ws, key):
    """Render one RGB before/after reference for a built-in or saved treatment."""
    cards, _ = _registry(ws)
    card = next((c for c in cards if c.key == key), None)
    if card is None:
        raise ValueError("Unknown effect.")
    if card.route == "python":
        return python_vfx.demo(ws, card)
    if card.family == "custom":
        count = min(12, card.frames)
        return tile(card.key[:20], *_expand(ws, card, count), count)
    return _reference(card)


def motion(ws, key, source, cut):
    """Yield ``(index, rgb)`` for the frames of ``source`` this treatment changes.

    :param source: RGBA float frames; a transition joins its two sides at frame ``cut``.
    """
    cards, _ = _registry(ws)
    card = next((c for c in cards if c.key == key), None)
    if card is None:
        raise ValueError("Unknown effect.")
    if card.route == "python":
        raise ValueError("Use the stored demo or a trusted SDK trial for Python effects.")
    if card.route == "blend":
        for i, frame in enumerate(source):
            top = source[(i + len(source) // 2) % len(source)]
            yield i, rgb(composite_frame([frame, top * 0.65], blend_mode=card.title))
        return
    transition = card.route == "transition"  # Saved custom treatments are transitions too.
    room = min(cut, len(source) - cut) if transition else len(source)
    count = max(2, min(room, card.frames or room))
    args, body = _expand(ws, card, count)
    if "transition" in body:
        frames = compare(args, body, count, source=source, cut=cut)
    else:
        frames = compare(args, body, count, source=source[:count])
    for i, _, result in frames:
        yield i, rgb(result)


def cards(ws):
    """List built-in and saved treatments without rendering previews."""
    return _registry(ws)[0]


def _media_tile(ws, row, position):
    """Fit the existing checkerboard or video samples into a catalog tile."""
    info = inspect_overlay(ws, row["path"], 2)
    with Image.open(BytesIO(info["sheets"][0])) as sheet:
        sample = ImageOps.pad(sheet.convert("RGB"), (2 * W, H), color="#191c23")
    return labelled(f"{position}. {row['kind']} / {row['title'][:32]}", [np.asarray(sample)])


def catalog(ws, intent="", category="", page=1, limit=6, used=(), images=True, placement=None,
            types=None, scope=None):
    """Rank treatments and local media together, decoding only the requested page."""
    intent = intent.strip()
    if not intent.startswith(("local:", "shared:")):
        intent = canonical_recipe_id(intent.casefold())
    used = tuple(canonical_recipe_id(key) for key in used)
    types = types or ("vfx", "asset", "overlay")
    cards, invalid = _registry(ws) if "vfx" in types else ([], 0)
    categories = sorted({"python", "asset", "overlay", "image", "video", "subtitle"}
                        | {v for c in cards for v in (c.route, c.family)})
    media = {}
    if placement in (None, "overlay") and ("asset" in types or "overlay" in types):
        usage = VFXUsage(engine="media", placements=("overlay",))
        for row in visual_assets.entries(ws):
            route = "asset" if row["collection"] == "assets" else "overlay"
            if route not in types:
                continue
            media[row["asset_id"]] = row
            cards.append(Card(
                row["asset_id"], row["kind"], route, row["title"],
                description=row.get("description", ""), tags=tuple(row.get("tags", ())),
                scope=row["scope"], usage=usage,
            ))
    if category and category not in categories:
        raise ValueError("Choose category from " + ", ".join(categories))
    candidates = [
        c
        for c in cards
        if (not category or category in (c.family, c.route))
        and (scope is None or scope == (c.scope or "builtin"))
        and (placement is None or placement in c.usage.placements)
    ]
    ranked, mode = rank(candidates, intent, used)
    # Collapse exact equivalents after matching so every saved name remains searchable.
    unique = {}
    for card in ranked:
        identity = card.identity or card.key
        if identity not in unique or card.key == intent.strip().casefold():
            unique[identity] = card
    ranked = list(unique.values())
    start = (page - 1) * limit
    items, tiles = [], []
    for card in ranked[start : start + limit]:
        item = dict(
            id=card.key,
            route=card.route,
            family=card.family,
            engine=card.usage.engine,
            placements=list(card.usage.placements),
            requires=list(card.usage.requires),
        )
        if card.key in media:
            row = media[card.key]
            item.update(kind=card.route, path=row["path"], media_type=row["kind"],
                        name=card.title, scope=card.scope)
            for field in ("description", "tags", "source_provider", "license_verified"):
                if field in row:
                    item[field] = row[field]
        elif card.route == "python":
            item.update(
                kind="python",
                slug=card.slug,
                revision=card.revision,
                preview="stored_demo",
                sdk_transition_roles=["outgoing", "incoming", "post"],
                needs="clipflow.sdk.prepare_python_trial",
            )
        elif card.revision:
            item["kind"] = "recipe"
        else:
            item["kind"] = "primitive"
        if card.route == "blend":
            item["needs"] = "overlay.path and optional source_start_seconds, opacity"
        if card.frames:
            item["max_frames"] = card.frames
        if card.family == "custom":
            item["name"] = card.title
            if card.description:
                item.update(
                    scope=card.scope or "personal", description=card.description, tags=list(card.tags)
                )
        if card.key in used:
            item["used"] = True
        if images:
            if card.key in media:
                if card.family == "subtitle":
                    item["preview"] = "inspect separately"
                else:
                    try:
                        tiles.append(_media_tile(ws, media[card.key], len(items) + 1))
                    except (ValueError, OSError, RuntimeError, IndexError, Image.DecompressionBombError):
                        item["preview"] = "unavailable"
            elif card.route == "python":
                try:
                    tiles.append(python_vfx.demo(ws, card))
                except (ValueError, OSError, IndexError):
                    item["preview"] = "unavailable"
                    invalid += 1
            elif card.family == "custom":
                count = min(12, card.frames)
                tiles.append(tile(card.key[:20], *_expand(ws, card, count, shot=placement == "shot"), count))
            else:
                tiles.append(_reference(card, placement == "shot"))
        items.append(item)
    hint = "Call audition with video, start_frame, duration_frames and candidates as VFX IDs. Use cut_frame at a join. Omit it for shot placement."
    if any(item["id"] in media for item in items):
        hint = ("Inspect media via overlay with asset_id=id. Use path with add or audition blend:screen "
                "with overlay.path. For ASS use sample and encode first. " + hint)
    if any(item["route"] == "python" for item in items):
        hint += " For Python, pass the candidate returned by clipflow.sdk.prepare_python_trial with trusted code. Demo tiles show two stored samples."
    return dict(
        mode=mode,
        items=items,
        total=len(ranked),
        categories=categories,
        invalid_custom=invalid,
        next_page=page + 1 if start + limit < len(ranked) else None,
        next=hint,
        sheets=[contact(tiles)] if tiles else [],
    )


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
    from clipflow.application.mcp.visual_assets import materialize

    if Path(overlay.path).suffix.lower() == ".ass":
        raise ValueError("Encode ASS as a transparent video before audition.")
    path = materialize(ws, overlay.path)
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
        path=layer.source_id,
        **overlay.model_dump(mode="json", exclude_unset=True, exclude={"opacity", "path"}),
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


def _draft(candidate, rate):
    """Validate a self-contained draft without allocating a recipe ID or writing a snapshot."""
    follow = False
    if "recipe" in candidate:
        if candidate.keys() - {"recipe", "frames", "follow_wipe"} or "frames" not in candidate:
            raise ValueError("Use recipe with frames and optional follow_wipe.")
        raw = candidate["recipe"]
        if not isinstance(raw, dict) or "duration_frames" in raw:
            raise ValueError("Supply the recipe body with frames outside it.")
        raw = dict(raw, duration_frames=candidate["frames"])
        follow = candidate.get("follow_wipe", False)
    elif "transition" in candidate:
        if candidate.keys() - {"transition", "follow_wipe"}:
            raise ValueError("Use transition with optional follow_wipe.")
        raw = candidate["transition"]
        follow = candidate.get("follow_wipe", False)
    else:
        raw = candidate
    if not isinstance(raw, dict):
        raise ValueError("Expected a transition object.")
    step = PlanTransition.model_validate({"after_clip": 0, **raw})
    return Snapshot(name="Draft", fps=max(1, round(rate)), transition=detached_body(step), follow_wipe=follow)


def _expand_draft(snapshot, candidate, count, *, shot=False):
    """Use the same timing and wipe fitting as a persisted recipe."""
    timed = TimedRecipe.model_validate(snapshot.transition)
    if shot and not timed.standalone:
        raise ValueError("Transitions need cut_frame on the absolute video clock.")
    body = expand_recipe(timed, count, None if shot else 0, shot, snapshot.follow_wipe, snapshot.fps, {})
    if shot:
        return body["stack"], {}
    return candidate, body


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
    include_draft_settings=False,
):
    """Compare one to three treatments on matching frames, leaving the baseline untouched."""
    n = duration_frames
    cut = None if cut_frame is None else cut_frame - start_frame
    if cut_frame is not None and not start_frame < cut_frame < start_frame + n:
        raise ValueError("cut_frame must lie strictly inside the preview.")
    cards = {c.key: c for c in _registry(ws)[0]}
    if overlay is not None and not any(isinstance(k, str) and k.startswith("blend:") for k in candidates):
        raise ValueError("Use overlay with at least one blend: candidate.")
    source, rate = read_preview_frames(ws.video(video, allow_generated=True), start_frame, n)
    rows = [[rgb(f) for f in source]]
    items = []
    drafts = {}
    for index, key in enumerate(candidates, 1):
        count = n
        draft = None
        item = {}
        if isinstance(key, dict) and "python_id" in key:
            effect = key["python_id"]
            card = cards.get(effect) if isinstance(effect, str) else None
            if card is None or card.route != "python":
                raise ValueError("Unknown Python VFX revision.")
            rows.append(python_vfx.prepared_frames(ws, card, key, start_frame, source, rate))
            items.append(dict(id=effect, route="python", start_frame=start_frame, frames=n, settings=key))
            continue
        if isinstance(key, dict) and ("duration_frames" in key or "transition" in key or "recipe" in key):
            draft = _draft(key, rate)
            count = min(n, draft.transition["duration_frames"])
            config, body = _expand_draft(draft, key, count, shot=cut is None)
            item.update(id=f"draft-{index}", route="transition" if body else "stack")
        elif isinstance(key, dict):
            stack = EffectStack.model_validate(key)
            if not stack.effects:
                raise ValueError("Supply at least one effect.")
            config = stack.model_dump(mode="json", exclude_unset=True)
            body = {}
            item.update(id=f"stack-{index}", route="stack")
        else:
            key = canonical_recipe_id(key)
            if key not in cards:
                raise ValueError(f"Unknown VFX ID {key}. Browse catalog first.")
            card = cards[key]
            if card.route == "python":
                raise ValueError(
                    "Use clipflow.sdk.prepare_python_trial with a trusted render function for this window."
                )
            if card.route == "blend":
                output, item = _blend(ws, video, start_frame, source, rate, card, overlay)
                rows.append(output)
                items.append(item)
                continue
            count = min(n, card.frames or n)
            config, body = _expand(ws, card, count, shot=cut is None)
            route = "stack" if card.at_cut and "transition" not in body else card.route
            item.update(id=key, route=route)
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
                if draft is not None:
                    config, body = _expand_draft(draft, key, count)
                else:
                    config, body = _expand(ws, card, count)
            if count < n:
                item["fitted_to_frames"] = count
            item["required_at_cut"] = body["required_at_cut"]
            item["preview_handles"] = "hold" if body["transition"]["mode"] == "over" else "none"
            item["timing_warnings"] = body.get("timing_warnings", [])
        output = rows[0].copy()
        for local, _, result in compare(config, body, count, source, cut):
            output[local] = rgb(result)
        item.update(start_frame=start_frame + local - count + 1, frames=count)
        if draft is not None:
            drafts[index] = draft
        if draft is None or not body or include_draft_settings:
            item["settings"] = config
        rows.append(output)
        items.append(item)
    memo = {}
    for index, draft in drafts.items():
        item = items[index - 1]
        item["duplicate_check"] = draft_check(ws, draft, memo)
        # Compare every rendered frame, including instants omitted from the contact sheet.
        for prior in drafts:
            if prior >= index:
                break
            error = max(int(np.abs(a.astype("i2") - b).max()) for a, b in zip(rows[prior], rows[index]))
            item.setdefault("preview_max_error", {})[items[prior - 1]["id"]] = error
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
