"""Rank the visual registry by exact names, lexical evidence and local semantic similarity."""

import re
import sqlite3
from collections import OrderedDict
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock, Thread
from typing import get_args

from clipflow.core.contracts.effects.compositing import BlendMode
from clipflow.core.contracts.effects.effect_stack import PlainEffect
from clipflow.core.contracts.effects.visual_recipe import VFXUsage
from clipflow.core.files import digest_json

# Concepts describe the visual outcome independently of the JSON implementation.
_CONCEPTS = {
    "blend two shots superimpose double exposure second image": "normal screen overlay soft_light lighten multiply darken difference add",
    "combine bright highlights remove black glow": "screen add lighten",
    "deep shadows dark texture remove white": "multiply darken",
    "contrast texture gentle light": "overlay soft_light",
    "negative psychedelic inversion compare": "difference",
    "impact punch collision recoil vibration camera hit": "camera_shake",
    "speed fast movement chase push in pull out zoom rush": "zoom_blur transform",
    "follow sideways action pan swipe smear directional motion": "directional_blur",
    "spinning rotation tilt geometry": "transform",
    "prism double color separation red blue fringes": "chromatic_aberration",
    "flash high exposure": "flash",
    "soft blur lens defocus depth haze": "blur",
    "composite transparency matte focus isolate": "mask opacity",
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


def stack_models():
    """Map every kind in the effect stack to its model."""
    return {
        kind: model
        for model in get_args(PlainEffect)
        for kind in get_args(model.model_fields["kind"].annotation)
    }


@lru_cache(maxsize=1)
def builtins():
    """Register frame operations and overlay modes with a built-in preview."""
    keys = sorted(stack_models().keys() - {"python", "pixel_code"})
    cards = [Card(key, "stack", "stack", key) for key in keys]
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


def _tokens(query):
    return re.findall(r"\w+", query.replace("_", " "))


def lexical(cards, query):
    """Search quoted terms without rebuilding FTS for repeated queries."""
    tokens = _tokens(query)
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


def _trim_embeddings():
    while len(_EMBEDDINGS) > 8192:
        _EMBEDDINGS.popitem(last=False)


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
    _trim_embeddings()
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
                    _trim_embeddings()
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


@contextmanager
def _vector_cache(ws):
    token = _CACHE.set(ws.cache_path("visual-vectors-v1"))
    try:
        yield
    finally:
        _CACHE.reset(token)


def workspace_rank(ws, cards, query, used=(), *, fast=False):
    """Bind the private vector cache only for the duration of this search."""
    if fast or not query:
        return rank(cards, query, used, fast=fast)
    with _vector_cache(ws):
        return rank(cards, query, used)


def semantic_ready(ws, cards, seconds):
    """Load the text encoder in the background, waiting a limited time for it.

    The first search of an edit took 91 s, because the model loaded while transcription used
    every core.

    Returns:
        False while the model is still loading. True once the attempt ended, even if it failed.
    """
    global _warming

    def load():
        # The next ranked search repeats and reports any failure.
        with _vector_cache(ws), suppress(Exception):
            semantic(cards, "effect")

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

    from clipflow.picture.effects.search.encoder import LocalTextEncoder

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
        terms = set(_tokens(query))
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
    return ordered, mode
