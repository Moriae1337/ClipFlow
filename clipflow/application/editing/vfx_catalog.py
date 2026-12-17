"""Rank the visual registry by exact names, lexical evidence and local semantic similarity."""

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import get_args

from clipflow.application.editing.effect_catalog import unified_catalog
from clipflow.contracts.compositing import BlendMode

# Concepts describe the visual outcome independently of the JSON implementation.
_CONCEPTS = {
    "blend two shots superimpose double exposure second image": "normal screen overlay soft_light lighten multiply darken difference add",
    "combine bright highlights remove black glow": "screen add lighten",
    "deep shadows dark texture remove white": "multiply darken",
    "contrast texture gentle light": "overlay soft_light",
    "negative psychedelic inversion compare": "difference",
    "impact punch collision recoil vibration camera hit": "impact bass earthquake twitch shake shake_cut handheld elastic camera_shake camera_hit micro vertical horizontal rotational random",
    "speed fast movement chase push in pull out zoom rush": "zoom_blur crash_zoom camera_hit radial_glow transform",
    "follow sideways action pan swipe smear directional motion": "directional_blur whip_pan whip_tilt push cover reveal slide",
    "ghost afterimage lingering silhouette motion memory trail": "echo trails ghosting time_displacement",
    "slow choppy cadence freeze time stepping": "posterize_time strobe_light",
    "motion blur smoothing action shutter": "pixel_motion_blur spin_blur",
    "psychic energy distortion bending space organic liquid heat": "liquid_warp turbulent_displace wave_warp ripple bulge twirl turbulent wave displacement displacement_map lens_distortion",
    "perspective tilt deform stretch corners shape geometry": "mesh_warp bezier_warp corner_pin optics_compensation polar_coordinates",
    "spinning rotation dizzy circular movement": "orbit spin spin_blur twirl",
    "glitch broken signal VHS digital corrupted pixels": "pixel_sort pixel_sorting datamosh_style signal_interference digital_glitch bad_tv scanlines vhs glitch",
    "prism double color separation red blue fringes": "rgb_split chromatic_aberration chromatic_blur prism",
    "energy luminous outline electric ink silhouette edges": "edge_glow find_edges cartoon emboss",
    "sun rays bright warm glow light cinematic halo": "glow light_rays lens_flare light_leaks light_leak halation glow_dissolve bloom light_sweep radial_glow",
    "flash contrast negative high exposure": "flash invert one_frame_negative",
    "reveal hide opening wipe boundary split": "iris_wipe radial_wipe linear_wipe gradient_wipe block_dissolve venetian_blinds venetian_grid split_open split_close strips turbulent_noise",
    "3d page flip fold panels tiles": "mosaic_transition cube_rotation page_turn card_flip",
    "film texture grain analog pattern procedural noise": "analog fractal_noise turbulent_noise grain grid checkerboard",
    "soft blur lens defocus depth haze": "soft_focus camera_lens_blur blur box_blur compound_blur",
    "color grading tint palette saturation": "grade selective hue look cold_noir gradient_ramp four_color_gradient",
    "composite transparency matte focus isolate": "mask opacity effect_graph vignette",
}


@dataclass(frozen=True)
class Card:
    key: str
    family: str
    route: str
    title: str
    frames: int = 0
    revision: str = ""

    @property
    def terms(self):
        short = self.key.split(":")[-1]
        tags = [hint for hint, names in _CONCEPTS.items() if short in names.split()]
        return " ".join([self.title.replace("_", " "), *tags, self.family, self.route])


@lru_cache(maxsize=1)
def builtins():
    """Keep aliases out of the candidate pool and prefer stack operations for overlaps."""
    data = unified_catalog()
    cards = []
    for key, row in data["effects"].items():
        route = "stack" if "stack" in row else "animation"
        cards.append(Card(key, route, route, key))
    cards.extend(Card(k, "temporal", "temporal", k) for k in data["temporal"])
    for group, entries in data["recipes"].items():
        for key, spec in entries.items():
            route = "transition" if key.startswith("transition:") else "recipe"
            cards.append(Card(key, group, route, key.split(":")[1], spec.get("frames", 0), spec["revision"]))
    cards.extend(Card("blend:" + mode, "blend", "blend", mode) for mode in get_args(BlendMode))
    return tuple(cards)


def lexical(cards, query):
    """Run weighted FTS5 BM25 with user input reduced to quoted tokens."""
    tokens = re.findall(r"\w+", query.replace("_", " "))
    if not tokens:
        return []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE entries USING fts5(title, terms)")
        db.executemany("INSERT INTO entries VALUES (?,?)", [(c.title, c.terms) for c in cards])
        clause = " OR ".join(f'"{term}"' for term in tokens)
        return [
            i - 1
            for (i,) in db.execute(
                "SELECT rowid FROM entries WHERE entries MATCH ? ORDER BY bm25(entries,4,1),rowid", (clause,)
            )
        ]


_LOCK = Lock()


@lru_cache(maxsize=2)
def _vectors(docs):
    from clipflow.catalog.encoder import LocalTextEncoder

    encoder = LocalTextEncoder()
    return encoder, encoder.encode(list(docs))


def semantic(cards, query):
    """Cache only the current catalog vectors. Queries are never persisted."""
    import numpy as np

    with _LOCK:
        encoder, vectors = _vectors(tuple(c.terms for c in cards))
        scores = vectors @ encoder.encode([query])[0]
    return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] >= 0.22]


def rank(cards, query, used=()):
    """Fuse independently ranked lists, keeping explicit identifiers first."""
    query = query.strip().casefold()
    if not query or not cards:
        return list(cards), "browse" if not query else "empty"
    mode = "hybrid"
    try:
        words = lexical(cards, query)
    except sqlite3.OperationalError:
        mode = "tokens+semantic"
        terms = set(re.findall(r"\w+", query.replace("_", " ")))
        words = [i for i, c in enumerate(cards) if terms.intersection(c.terms.lower().split())]
    try:
        meaning = semantic(cards, query)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError):
        meaning = []
        mode = "bm25" if mode == "hybrid" else "tokens"
    scores = {}
    for hits in (words, meaning):
        for pos, i in enumerate(hits[:40], 1):
            scores[i] = scores.get(i, 0) + 1 / (12 + pos)
    for i, card in enumerate(cards):
        if card.key == query or card.title.casefold().replace("_", " ") == query.replace("_", " "):
            scores[i] = 1
        elif i in scores and card.key in used:
            scores[i] *= 0.6
    ordered = [cards[i] for i in sorted(scores, key=lambda j: (-scores[j], cards[j].key))]
    # Avoid filling the first page with variants of the same transition family.
    first = []
    seen = set()
    for card in ordered:
        if card.route == "transition" and card.family in seen:
            continue
        if card.route == "transition":
            seen.add(card.family)
        first.append(card)
        if len(first) == 6:
            break
    return first + [card for card in ordered if card not in first], mode
