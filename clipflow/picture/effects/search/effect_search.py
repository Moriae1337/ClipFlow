"""Rank the visual registry by exact names, lexical evidence and local semantic similarity."""

import re
import sqlite3
from collections import OrderedDict
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock, Thread
from typing import get_args

from clipflow.core.contracts.effects.compositing import BlendMode
from clipflow.core.contracts.effects.temporal import TemporalEffect
from clipflow.core.contracts.effects.visual_recipe import VFXUsage
from clipflow.core.files import digest_json
from clipflow.picture.effects.effect_recipes import builtin_identity, builtin_usage
from clipflow.picture.effects.search.catalog import unified_catalog

# Concepts describe the visual outcome independently of the JSON implementation.
_CONCEPTS = {
    "hotspot hotspots": "bloom glow halation",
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
    """One searchable effect with its description and origin."""

    key: str
    family: str
    route: str
    title: str
    frames: int = 0
    revision: str = ""
    description: str = ""
    tags: tuple[str, ...] = ()
    usage: VFXUsage = VFXUsage()
    identity: str = ""
    scope: str = ""
    slug: str = ""

    @property
    def at_cut(self):
        return "transition" in self.usage.placements

    @property
    def terms(self):
        if self.route in ("asset", "overlay"):
            path = re.sub(r"[_./:-]+", " ", self.key.partition(":")[2])
            return " ".join([self.title, *self.tags, self.description, self.family, self.route, path]).strip()
        if self.route == "python":
            return " ".join([self.title, self.slug.replace("_", " "), *self.tags, self.description])
        short = self.key.split(":")[-1]
        tags = [hint for hint, names in _CONCEPTS.items() if short in names.split()]
        return " ".join(
            [self.title.replace("_", " "), *tags, self.family, self.route, *self.tags, self.description]
        ).rstrip()


@lru_cache(maxsize=1)
def builtins():
    """Keep aliases out of the candidate pool and prefer stack operations for overlaps."""
    data = unified_catalog()
    cards = []
    for key, row in data["effects"].items():
        if key == "pixel_code":
            continue  # An empty frame for the agent's own code has no look to search or preview.
        route = "stack" if "stack" in row else "animation"
        cards.append(Card(key, route, route, key))
    for key in data["temporal"]:
        history = TemporalEffect(id="sample", kind=key).lookback()
        usage = VFXUsage(requires=("frame", "frame_history")) if history else VFXUsage()
        cards.append(Card(key, "temporal", "temporal", key, usage=usage))
    for group, entries in data["recipes"].items():
        for key, spec in entries.items():
            usage = builtin_usage(key)
            route = "transition" if "transition" in usage.placements else "recipe"
            cards.append(
                Card(
                    key,
                    group,
                    route,
                    key.split(":", 1)[-1],
                    spec.get("frames", 0),
                    spec["revision"],
                    usage=usage,
                    identity=builtin_identity(key),
                )
            )
    blend = VFXUsage(placements=("overlay",), requires=("frame", "overlay"))
    cards.extend(Card("blend:" + mode, "blend", "blend", mode, usage=blend) for mode in get_args(BlendMode))
    return tuple(cards)


_LOCK = Lock()


@lru_cache(maxsize=2)
def _index(docs):
    """Cache only the most recent FTS snapshots, serialized by the caller."""
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute("CREATE VIRTUAL TABLE entries USING fts5(title, terms)")
    db.executemany("INSERT INTO entries VALUES (?,?)", docs)
    return db


def lexical(cards, query):
    """Search quoted terms without rebuilding FTS for repeated queries."""
    tokens = re.findall(r"\w+", query.replace("_", " "))
    if not tokens:
        return []
    clause = " OR ".join(f'"{term}"' for term in tokens)
    with _LOCK:
        db = _index(tuple((card.title, card.terms) for card in cards))
        return [
            i - 1
            for (i,) in db.execute(
                "SELECT rowid FROM entries WHERE entries MATCH ? ORDER BY bm25(entries,4,1),rowid", (clause,)
            )
        ]


_EMBEDDINGS: OrderedDict = OrderedDict()
# Separate from _LOCK, so lexical search keeps working while the model loads.
_ENCODE_LOCK = Lock()
_WARM_LOCK = Lock()
_warming = None
_CACHE = ContextVar("visual_vectors", default=None)


def _vectors(encoder, docs):
    """Reuse unchanged labels across filters and edits, never caching user queries."""
    identity = tuple(sorted(encoder.identity.items()))
    keys = [(identity, doc) for doc in docs]
    missing = list(dict.fromkeys(key for key in keys if key not in _EMBEDDINGS))
    for start in range(0, len(missing), 128):
        batch = missing[start:start + 128]
        vectors = encoder.encode([key[1] for key in batch])
        for key, vector in zip(batch, vectors):
            _EMBEDDINGS[key] = vector.copy()
    values = []
    for key in keys:
        values.append(_EMBEDDINGS[key])
        _EMBEDDINGS.move_to_end(key)
    while len(_EMBEDDINGS) > 8192:
        _EMBEDDINGS.popitem(last=False)
    return values


def _matrix(encoder, docs):
    """Keep one validated, non-pickle matrix per workspace across server restarts."""
    from tempfile import NamedTemporaryFile

    import numpy as np

    path = _CACHE.get()
    identity = tuple(sorted(encoder.identity.items()))
    if (path is None or len(docs) < 32 or not getattr(encoder, "dimension", None)
            or all((identity, doc) in _EMBEDDINGS for doc in docs)):
        return np.stack(_vectors(encoder, docs))
    key = digest_json([encoder.identity, docs]).encode("ascii")
    shape = (len(docs), encoder.dimension)
    size = shape[0] * shape[1] * 4
    try:
        with path.open("rb") as stream:
            if stream.read(len(key)) == key:
                payload = stream.read(size)
                if len(payload) == size and stream.read(33) == sha256(payload).digest():
                    values = np.frombuffer(payload, dtype="<f4").reshape(shape)
                    for doc, vector in zip(docs, values):
                        _EMBEDDINGS[(identity, doc)] = vector.copy()
                    while len(_EMBEDDINGS) > 8192:
                        _EMBEDDINGS.popitem(last=False)
                    return values
    except OSError:
        pass
    values = np.stack(_vectors(encoder, docs))
    if values.dtype == np.float32 and values.shape == shape:
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                payload = values.astype("<f4", copy=False).tobytes()
                stream.write(key + payload + sha256(payload).digest())
            tmp.replace(path)
        except OSError:
            if tmp is not None:
                with suppress(OSError):
                    tmp.unlink(missing_ok=True)
    return values


def workspace_rank(ws, cards, query, used=(), *, fast=False):
    """Bind the private vector cache only for the duration of this search."""
    if fast or not query:
        return rank(cards, query, used, fast=fast)
    token = _CACHE.set(ws.cache_path("visual-vectors-v1"))
    try:
        return rank(cards, query, used)
    finally:
        _CACHE.reset(token)


def semantic_ready(ws, cards, seconds):
    """Load the text encoder in the background, waiting a limited time for it.

    The first search of an edit took 91 s, because the model loaded while transcription used
    every core.

    Returns:
        False while the model is still loading. True once the attempt ended, even if it failed.
    """
    global _warming

    def load():
        token = _CACHE.set(ws.cache_path("visual-vectors-v1"))
        try:
            # The next ranked search repeats and reports any failure.
            with suppress(Exception):
                semantic(cards, "effect")
        finally:
            _CACHE.reset(token)

    if not cards:
        return True
    with _WARM_LOCK:
        if _warming is None:
            _warming = Thread(target=load, name="visual-encoder", daemon=True)
            _warming.start()
        thread = _warming
    thread.join(seconds)
    return not thread.is_alive()


def semantic(cards, query):
    """Rank with the locally cached text encoder."""
    import numpy as np

    from clipflow.source.catalog.encoder import LocalTextEncoder

    with _ENCODE_LOCK:
        encoder = LocalTextEncoder()
        vector = encoder.encode([query])[0]
        scores = _matrix(encoder, [c.terms for c in cards]) @ vector
    return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] >= 0.22]


def rank(cards, query, used=(), *, fast=False):
    """Fuse independently ranked lists, keeping explicit identifiers first."""
    exact = query.strip()
    query = exact.casefold()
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
        meaning = [] if fast else semantic(cards, query)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError):
        meaning = []
        fast = True
    if fast:
        mode = "bm25" if mode == "hybrid" else "tokens"
    scores = {}
    for hits in (words, meaning):
        for pos, i in enumerate(hits[:40], 1):
            scores[i] = scores.get(i, 0) + 1 / (12 + pos)
    for i, card in enumerate(cards):
        if card.key == exact:
            scores[i] = 2
        elif card.key.casefold() == query or card.title.casefold().replace("_", " ") == query.replace("_", " "):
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
