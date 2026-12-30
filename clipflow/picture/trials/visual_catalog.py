"""Discover visual treatments and render catalog references for Live and scripts."""

from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from clipflow.core.contracts.effects.visual_recipe import VFXUsage
from clipflow.picture.effects.custom_recipes import list_custom, load_custom
from clipflow.picture.effects.preview import (
    H,
    W,
    compare,
    contact,
    example,
    labelled,
    plate,
    rgb,
    tile,
)
from clipflow.picture.effects.python import python_trials as python_vfx
from clipflow.picture.effects.search.effect_search import Card, builtins, semantic_ready, workspace_rank
from clipflow.picture.effects.single_frame import effect_call
from clipflow.picture.overlays import assets as visual_assets
from clipflow.picture.overlays.local_overlays import inspect_overlay
from clipflow.picture.overlays.packages import audition_controls
from clipflow.picture.rendering.compositor import composite_frame
from clipflow.picture.trials.context import supports_layer_trial


def saved_cards(ws):
    """Return saved recipes and Python effects with the number of invalid entries."""
    saved = list_custom(ws, include_usage=True)
    cards = []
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


def _registry(ws):
    saved, invalid = saved_cards(ws)
    return [*builtins(), *saved], invalid


def expand_card(ws, card, count, *, shot=False):
    """Build the settings and recipe for a card at the requested frame count."""
    args = example(card, count)
    if card.route != "transition":
        return args, {}
    standalone = shot and "shot" in card.usage.placements
    body = load_custom(ws, card.key, count, card.revision, None if standalone else args["after_clip"], standalone)
    if standalone:
        return body["stack"], {}
    return args, body


@lru_cache(maxsize=160)
def _reference(card):
    if card.route == "blend":
        base, top = plate(0, 3), plate(1, 14)
        mixed = composite_frame([base, top * 0.65], blend_mode=card.title)
        return labelled(card.key, [rgb(base), rgb(mixed)])
    return tile(card.key, example(card, 12), {}, 12)


def _find_card(ws, key):
    cards, _ = _registry(ws)
    card = next((c for c in cards if c.key == key), None)
    if card is None:
        raise ValueError("Unknown effect.")
    return card


def preview(ws, key):
    """Render one RGB before/after reference for a built-in or saved treatment."""
    card = _find_card(ws, key)
    if card.route == "python":
        return python_vfx.demo(ws, card)
    if card.family == "custom":
        count = min(12, card.frames)
        return tile(card.key[:20], *expand_card(ws, card, count), count)
    return _reference(card)


def motion(ws, key, source, cut, *, shot=False):
    """Yield `(index, rgb)` for the frames of `source` this treatment changes.

    Args:
        source: RGBA float frames; a transition joins its two sides at frame `cut`.
    """
    card = _find_card(ws, key)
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
    args, body = expand_card(ws, card, count, shot=shot)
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
        if card.route in ("asset", "overlay") and card.key not in used:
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
        if item["engine"] != "media" or item.get("preview") == "unavailable":
            continue
        blend = "blend:" + item.get("blend_mode", "normal")
        if blend not in {card.key for card in builtins() if card.route == "blend"}:
            blend = "blend:normal"
        trials.append(dict(candidates=[effect, blend], overlay={"path": item["path"]}, combine=True))
        if len(trials) == 2:
            break
    return trials


class _NoPreview(Exception):
    """A card's sample could not be decoded; the catalog still lists the card."""


def _describe_card(ws, card, row):
    """Describe one treatment, or the local media in `row`, without rendering it."""
    item = dict(
        id=card.key,
        route=card.route,
        family=card.family,
        engine=card.usage.engine,
        placements=list(card.usage.placements),
        requires=list(card.usage.requires),
    )
    if row is not None:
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
            effect=dict(kind="python", id=card.key, params={}),
            needs=f"clipflow vfx-trust allow {card.key}",
            python=f'clipflow.sdk.effect(image, "{card.key}", frame=n, frame_count=total, workspace=".")',
        )
    else:
        item["kind"] = "recipe" if card.revision else "primitive"
        if call := effect_call(card.key):
            item["python"] = call
    if card.route == "blend":
        item["needs"] = "overlay.path and optional source_start_seconds, opacity"
    if card.frames:
        item["max_frames"] = card.frames
    if card.family == "custom":
        item["name"] = card.title
        if card.description:
            item.update(scope=card.scope or "personal", description=card.description, tags=list(card.tags))
    return item


def _card_tile(ws, card, row, position, *, shot):
    """Draw one catalog sample.

    Raises:
        _NoPreview: Local media or a stored Python demo cannot be decoded.
    """
    if row is not None:
        try:
            return _media_tile(ws, row, position)
        except (ValueError, OSError, RuntimeError, IndexError, Image.DecompressionBombError) as error:
            raise _NoPreview from error
    if card.route == "python":
        try:
            return python_vfx.demo(ws, card)
        except (ValueError, OSError, IndexError) as error:
            raise _NoPreview from error
    if card.family == "custom":
        count = min(12, card.frames)
        try:
            return tile(card.key[:20], *expand_card(ws, card, count, shot=shot), count)
        except ValueError as error:
            # Catalog browsing never starts a worker, including for nested saved references.
            raise _NoPreview from error
    return _reference(card)


def _catalog_hint(items, media, trials, loading):
    """Say how to try the listed treatments, most relevant step first."""
    hint = ("Try clipflow.sdk.audition('.', video, start_frame, duration_frames, candidates) with VFX IDs. "
            "Use cut_frame at a join.")
    if any(item["id"] in media for item in items):
        hint = ("Preview media with catalog images=true. Audition blend:screen "
                "with overlay.path. " + hint)
    engines = {item["editable"] for item in items if item.get("editable")}
    if engines & {"blender", "hyperframes"}:
        hint += " For trusted Blender or HyperFrames titles, pass matching controls in adapt.parameters."
    if engines:
        hint += " Copy editable sources with clipflow.sdk.checkout_overlay_source('.', path)."
    if any(item["route"] == "python" for item in items):
        hint += " For approved Python revisions pass the ID or effect object. Demo tiles show two stored samples."
    if any("python" in item for item in items):
        hint += (" In your own frame loop use the python line. image is a BGR uint8 picture. "
                 "If none fits, read every effect at once with clipflow.sdk.effect_index('.').")
    if trials:
        hint = ("Pass catalog_page to audition for a matching layer or use a layer_trials entry. "
                "Compare bypass, VFX, layer and both before choosing. " + hint)
    if loading:
        hint = ("Ranked by words only, because the meaning model is still loading. If nothing fits, search "
                "again later. " + hint)
    return hint


def _media_cards(ws, types):
    """Describe local images, videos and overlays as cards of the visual catalog."""
    rows, cards = {}, []
    usage = VFXUsage(engine="media", placements=("overlay",))
    for row in visual_assets.entries(ws):
        route = "asset" if row["collection"] == "assets" else "overlay"
        if route in types:
            rows[row["asset_id"]] = row
            cards.append(Card(
                row["asset_id"], row["kind"], route, row["title"],
                description=row.get("description", ""), tags=tuple(row.get("tags", ())),
                scope=row["scope"], usage=usage,
            ))
    return rows, cards


def _unique(ranked, intent):
    """Collapse exact equivalents after matching, so every saved name remains searchable."""
    unique = {}
    query = intent.strip().casefold()
    for card in ranked:
        identity = card.identity or card.key
        if identity not in unique or card.key == query:
            unique[identity] = card
    return list(unique.values())


def shot_candidates(ws, intent):
    """Rank built-in shot treatments without loading custom recipes or rendering tiles."""
    query = intent.strip().casefold()
    cards = [c for c in builtins() if "shot" in c.usage.placements]
    ranked, _ = workspace_rank(ws, cards, query, fast=True)
    candidates = [card.key for card in ranked[:2]]
    if not candidates:
        raise ValueError("No built-in shot match. Try different keywords or explicit candidates")
    return cards, candidates


def _page_items(ws, cards, media, used, images, shot):
    """Describe one page of cards.

    Returns:
        The described cards, their preview tiles and how many Python effects could not be shown.
    """
    items, tiles, failed = [], [], 0
    for card in cards:
        item = _describe_card(ws, card, media.get(card.key))
        if card.key in used:
            item["used"] = True
        if images:
            try:
                sample = _card_tile(ws, card, media.get(card.key), len(items) + 1, shot=shot)
            except _NoPreview:
                item["preview"] = "unavailable"
                failed += card.route == "python"
            else:
                tiles.append(sample)
        items.append(item)
    return items, tiles, failed


def catalog(ws, intent="", category="", page=1, limit=6, used=(), images=True, placement=None,
            types=None, scope=None, fast=False, load_seconds=None):
    """Rank treatments and local media together, decoding only the requested page.

    Args:
        load_seconds: Longest wait for the text encoder before ranking by words alone. None waits for it.
    """
    intent = intent.strip()
    if not intent.startswith(("local:", "shared:", "project:")):
        intent = intent.casefold()
    types = types or ("vfx", "asset", "overlay")
    cards, invalid = _registry(ws) if "vfx" in types else ([], 0)
    categories = sorted({"python", "asset", "overlay", "image", "video"}
                        | {v for c in cards for v in (c.route, c.family)})
    media = {}
    if placement in (None, "overlay") and ("asset" in types or "overlay" in types):
        media, found = _media_cards(ws, types)
        cards.extend(found)
    if category and category not in categories:
        raise ValueError("Choose category from " + ", ".join(categories))
    show_blends = category == "blend" or placement == "overlay" or intent.startswith("blend:")
    candidates = [
        c
        for c in cards
        if (show_blends or c.route != "blend")
        and (not category or category in (c.family, c.route))
        and (scope is None or scope == (c.scope or "builtin"))
        and (placement is None or placement in c.usage.placements)
    ]
    loading = bool(intent and not fast and load_seconds is not None
                   and not semantic_ready(ws, candidates, load_seconds))
    ranked, mode = workspace_rank(ws, candidates, intent, used, fast=fast or loading)
    ranked = _unique(ranked, intent)
    if intent and "vfx" in types and media:
        _surface_layer(ranked, used)
    start = (page - 1) * limit
    items, tiles, failed = _page_items(ws, ranked[start : start + limit], media, used, images, placement == "shot")
    trials = _layer_trials(items) if intent else []
    return dict(
        **({"layer_trials": trials} if trials else {}),
        **({"semantic": "loading"} if loading else {}),
        mode=mode,
        items=items,
        total=len(ranked),
        categories=categories,
        invalid_custom=invalid + failed,
        next_page=page + 1 if start + limit < len(ranked) else None,
        next=_catalog_hint(items, media, trials, loading),
        sheets=[contact(tiles)] if tiles else [],
    )
