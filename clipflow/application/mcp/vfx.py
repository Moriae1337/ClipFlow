"""Provide scoped discovery and non-destructive comparisons of ClipFlow visual treatments."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from clipflow.application.editing.recipe_registry import canonical_recipe_id, expand_recipe, visual_recipe
from clipflow.application.editing.vfx_catalog import Card, builtins, workspace_rank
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
from clipflow.application.mcp.overlay_packages import audition_controls
from clipflow.application.mcp.overlay_timing import overlay_plan
from clipflow.application.mcp.visual_checks import draft_check
from clipflow.application.mcp.visual_trial import suggested_layer, supports_layer_trial
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.plan import PlanTransition
from clipflow.contracts.vfx_usage import VFXUsage
from clipflow.contracts.visual_recipe import TimedRecipe
from clipflow.rendering.compositor import composite_frame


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


def motion(ws, key, source, cut, *, shot=False):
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
    transition = card.at_cut and not (shot and "shot" in card.usage.placements)
    room = min(cut, len(source) - cut) if transition else len(source)
    count = max(2, min(room, card.frames or room))
    args, body = _expand(ws, card, count, shot=shot)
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


def _surface_layer(ranked, used):
    """Expose one nearby media match while preserving the leading three and pagination."""
    for index, card in enumerate(ranked[:12]):
        if card.route in ("asset", "overlay") and card.family != "subtitle" and card.key not in used:
            if index >= 6:
                ranked.insert(3, ranked.pop(index))
            break


def _layer_trials(items):
    """Offer a comparison using a compatible shot treatment and up to two layer paths."""
    effect = next((item["id"] for item in items if supports_layer_trial(item)), None)
    if not effect:
        return []
    trials = []
    for item in items:
        if item["engine"] != "media" or item["media_type"] == "subtitle" or item.get("preview") == "unavailable":
            continue
        blend = "blend:" + item.get("blend_mode", "normal")
        if blend not in {card.key for card in builtins() if card.route == "blend"}:
            blend = "blend:normal"
        trials.append(dict(candidates=[effect, blend], overlay={"path": item["path"]}, combine=True))
        if len(trials) == 2:
            break
    return trials


def catalog(ws, intent="", category="", page=1, limit=6, used=(), images=True, placement=None,
            types=None, scope=None, fast=False):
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
    ranked, mode = workspace_rank(ws, candidates, intent, used, fast=fast)
    # Collapse exact equivalents after matching so every saved name remains searchable.
    unique = {}
    for card in ranked:
        identity = card.identity or card.key
        if identity not in unique or card.key == intent.strip().casefold():
            unique[identity] = card
    ranked = list(unique.values())
    if intent and "vfx" in types and media:
        _surface_layer(ranked, used)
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
            for field in ("description", "tags", "source_provider", "license_verified", "editable", "blend_mode"):
                if field in row:
                    item[field] = row[field]
            if item.get("editable") and item.get("path", "").endswith("/title.mov"):
                details = audition_controls(ws, item["path"])
                if "controls" in details:
                    item["controls"] = details["controls"]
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
    if any(item.get("editable") for item in items):
        hint += (" Audition fits editable titles to the shot. Pass adapt.parameters with matching controls "
                 "for a trusted render, or use overlay_source to copy the code.")
    if any(item["route"] == "python" for item in items):
        hint += " For Python, pass the candidate returned by clipflow.sdk.prepare_python_trial with trusted code. Demo tiles show two stored samples."
    trials = _layer_trials(items) if intent else []
    if trials:
        hint = ("Try a layer_trials entry in audition with video, start_frame and duration_frames. "
                "Compare bypass, VFX, layer and both before choosing. " + hint)
    return dict(
        **({"layer_trials": trials} if trials else {}),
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


def _blend(ws, video, start, source, rate, card, overlay, *, preview_path=None, effects=None):
    """Use the composition renderer so the trial and add share sampling and opacity."""
    if overlay is None:
        raise ValueError(
            "Blend candidates need overlay with path and optional source_start_seconds and opacity."
        )
    from clipflow.application.mcp.visual_assets import materialize

    if Path(overlay.path).suffix.lower() == ".ass":
        raise ValueError("Encode ASS as a transparent video before audition.")
    path = preview_path or materialize(ws, overlay.path)
    n = len(source)
    height, width = source[0].shape[:2]
    reference = overlay.path if preview_path else path.relative_to(ws.root).as_posix()
    layer, reader = overlay_plan(path, reference, video, rate, width, height, start, n, card.title, overlay, effects)
    with reader as (process, warnings):
        output = [rgb(process(frame[..., :3], i)) for i, frame in enumerate(source)]
    settings = dict(
        video=video,
        start_frame=start,
        duration_frames=n,
        layer_id=layer.id,
        blend_mode=card.title,
        path=layer.source_id,
        source_start_seconds=layer.source_start_seconds,
        opacity=layer.opacity.model_dump(mode="json", exclude_none=True)["value"],
    )
    if effects is not None:
        settings["effects"] = effects.model_dump(mode="json", exclude_unset=True)
    return output, dict(
        id=card.key,
        route="blend",
        action="add",
        start_frame=start,
        frames=n,
        settings=settings,
        warnings=warnings,
    )


def _pinned_overlay(overlay, settings):
    """Use the same file and in-point for the standalone and combined rows."""
    return overlay.model_copy(update={
        "path": settings["path"],
        "source_start_seconds": settings["source_start_seconds"],
    })


def _suggested_rows(ws, video, start, source, treated, rate, card, overlay):
    """Read optional media without importing it or changing the project."""
    path = ws.visual_asset(overlay.path)
    with TemporaryDirectory() as temp:
        if path.suffix.lower() in {".jpg", ".jpeg", ".webp"}:
            converted = Path(temp) / "sample.png"
            visual_assets.still(path).save(converted)
            path = converted
        layer, item = _blend(ws, video, start, source, rate, card, overlay, preview_path=path)
        both, _ = _blend(ws, video, start, treated, rate, card, overlay, preview_path=path)
    return layer, item, both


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


def _adaptive_rows(ws, video, start, source, rate, cards, rows, items, original, options, grants):
    """Append a revised baseline and a fitted layer with replayable settings."""
    from clipflow.application.mcp.adaptive_trial import placement, render_variant
    from clipflow.application.mcp.visual_trial import BlendSource

    trial = next(item for item in items if item["route"] == "blend")
    settings = trial["settings"]
    effects = placement(source, options)
    layer = BlendSource(path=original, opacity=settings["opacity"],
                        source_start_seconds=settings["source_start_seconds"])
    result = dict(path=original, status="placement_only")
    if options.parameters:
        try:
            revision = render_variant(ws, original, options.parameters, grants)
        except (OSError, ValueError, RuntimeError, SubprocessError) as exc:
            result["reason"] = str(exc)[:240]
        else:
            result.update(status=revision["status"], media=revision["media"])
            layer = layer.model_copy(update={"path": revision["media"]})
    variants = [("Fitted", effects)]
    if result["status"] == "rendered":
        variants.insert(0, ("Revised", None))
    for label, stack in variants:
        output, item = _blend(
            ws, video, start, source, rate, cards[trial["id"]], layer,
            preview_path=ws.visual_asset(original) if layer.path == original else None, effects=stack,
        )
        item["id"] = label + " " + trial["id"]
        rows.append(output)
        items.append(item)
    result["fitted_item"] = len(items)
    result["sdk"] = {k: v for k, v in items[-1]["settings"].items() if k not in ("video", "layer_id")}
    return result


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
    combine=None,
    context=None,
    adapt=None,
    grants=(),
):
    """Compare one to three treatments on matching frames, leaving the baseline untouched."""
    suggestion = suggested_layer(context, candidates, combine, cut_frame, images, movie, overlay)
    n = duration_frames
    cut = None if cut_frame is None else cut_frame - start_frame
    if cut_frame is not None and not start_frame < cut_frame < start_frame + n:
        raise ValueError("cut_frame must lie strictly inside the preview.")
    cards = {c.key: c for c in _registry(ws)[0]}
    if combine and (
        len(candidates) != 2 or overlay is None
        or not isinstance(candidates[1], str) or not candidates[1].startswith("blend:")
        or (isinstance(candidates[0], str) and candidates[0].startswith("blend:"))
    ):
        raise ValueError("For combine use [one VFX, one blend: mode] and overlay.path.")
    if overlay is not None and not any(isinstance(k, str) and k.startswith("blend:") for k in candidates):
        raise ValueError("Use overlay with at least one blend: candidate.")
    source, rate = read_preview_frames(ws.video(video, allow_generated=True), start_frame, n)
    rows = [[rgb(f) for f in source]]
    items = []
    drafts = {}
    selected = suggestion[0] if suggestion else 1
    treated = list(source) if combine or suggestion else None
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
            if combine:
                treated = [frame.astype(np.float32) / 255 for frame in rows[-1]]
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
            if treated is not None and index == selected:
                treated[local] = result.copy()
        item.update(start_frame=start_frame + local - count + 1, frames=count)
        if draft is not None:
            drafts[index] = draft
        if draft is None or not body or include_draft_settings:
            item["settings"] = config
        rows.append(output)
        items.append(item)
    automatic = None
    if suggestion:
        _, blend_id, suggested = suggestion
        automatic = dict(path=suggested.path, status="unavailable")
        try:
            if overlay is None:
                layer_row, layer, output = _suggested_rows(
                    ws, video, start_frame, source, treated, rate, cards[blend_id], suggested
                )
                rows.append(layer_row)
                items.append(layer)
            else:
                pinned = _pinned_overlay(overlay, items[1]["settings"])
                output, layer = _blend(ws, video, start_frame, treated, rate, cards[blend_id], pinned)
        except (OSError, ValueError, RuntimeError, SubprocessError, Image.DecompressionBombError):
            automatic["reason"] = "Check availability, decoding and duration of the suggested file."
        else:
            automatic["status"] = "compared"
            automatic.update(audition_controls(ws, suggested.path))
    elif overlay is not None:
        details = audition_controls(ws, overlay.path)
        if details:
            for item in items:
                if item.get("route") == "blend":
                    item["editable_layer"] = dict(path=overlay.path, **details)
                    break
    if combine:
        # Match the sampled timing of row one, including bypass outside a fitted effect.
        pinned = _pinned_overlay(overlay, items[1]["settings"])
        output, layer = _blend(ws, video, start_frame, treated, rate, cards[candidates[1]], pinned)
    if combine or (automatic and automatic["status"] == "compared"):
        rows.append(output)
        items.append(dict(
            id=f"{items[selected - 1]['id']} + {layer['id']}", route="combination",
            start_frame=start_frame, frames=n, components=[selected, len(items)],
            order=f"Apply treatment {selected} to the base, then add layer {len(items)} above it.",
        ))
    adaptive = None
    matched = automatic if automatic and automatic["status"] == "compared" else None
    path = matched["path"] if matched else overlay.path if overlay else None
    details = matched or next((item["editable_layer"] for item in items if "editable_layer" in item), {})
    if adapt is not None and not path:
        raise ValueError("Adaptation requires an overlay or a matching catalog layer.")
    if adapt is not None or (details.get("editable") in ("blender", "hyperframes") and (images or movie)):
        from clipflow.application.mcp.adaptive_trial import Adaptation

        adaptive = _adaptive_rows(ws, video, start_frame, source, rate, cards, rows, items,
                                  path, adapt or Adaptation(), grants)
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
        **({"automatic_layer": automatic} if automatic else {}),
        **({"adaptation": adaptive} if adaptive else {}),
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
