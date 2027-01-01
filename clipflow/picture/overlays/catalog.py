"""Search local overlays and pictures by intent and show samples of the matches."""

import re
import sqlite3
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from clipflow.core.files import digest_json
from clipflow.core.workspace import Workspace
from clipflow.picture.overlays.files import entries, inspect_overlay

if TYPE_CHECKING:
    from clipflow.picture.overlays.encoder import LocalTextEncoder

AssetType = Literal["asset", "overlay"]
Scope = Literal["project", "personal", "shared"]
_TILE = (448, 156)
_LABEL = 30


@dataclass(frozen=True)
class Card:
    """One searchable file.

    Attributes:
        key: Asset id, `local:`, `shared:` or `project:` with a path.
        family: `image` or `video`.
        route: `asset` or `overlay`.
    """

    key: str
    family: str
    route: str
    title: str
    description: str = ""
    tags: tuple[str, ...] = ()

    @property
    def terms(self) -> str:
        """Everything a search can match, as one text."""
        path = re.sub(r"[_./:-]+", " ", self.key.partition(":")[2])
        return " ".join([self.title, *self.tags, self.description, self.family, self.route, path]).strip()


# Ranking by words.

_INDEX_LOCK = Lock()


@lru_cache(maxsize=2)
def _index(docs: tuple[tuple[str, str], ...]) -> sqlite3.Connection:
    """Cache only the most recent FTS snapshots, serialized by the caller."""
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute("CREATE VIRTUAL TABLE entries USING fts5(title, terms)")
    db.executemany("INSERT INTO entries VALUES (?,?)", docs)
    return db


def _tokens(query: str) -> list[str]:
    return re.findall(r"\w+", query.replace("_", " "))


def _by_words(cards: Sequence[Card], query: str) -> list[int]:
    """Rank card positions by quoted terms without rebuilding FTS for repeated queries."""
    tokens = _tokens(query)
    if not tokens:
        return []
    clause = " OR ".join(f'"{term}"' for term in tokens)
    with _INDEX_LOCK:
        db = _index(tuple((card.title, card.terms) for card in cards))
        found = db.execute("SELECT rowid FROM entries WHERE entries MATCH ? ORDER BY bm25(entries,4,1),rowid", (clause,))
        return [i - 1 for (i,) in found]


# Ranking by meaning.

_EMBEDDINGS: OrderedDict[tuple, np.ndarray] = OrderedDict()
# Separate from _INDEX_LOCK, so search by words keeps working while the model loads.
_ENCODE_LOCK = Lock()
_WARM_LOCK = Lock()
_warming: Optional[Thread] = None


def _trim_embeddings() -> None:
    while len(_EMBEDDINGS) > 8192:
        _EMBEDDINGS.popitem(last=False)


def _vectors(encoder: "LocalTextEncoder", docs: list[str]) -> np.ndarray:
    """Reuse unchanged labels across filters and edits, never caching user queries."""
    identity = tuple(sorted(encoder.identity.items()))
    keys = [(identity, doc) for doc in docs]
    missing = list(dict.fromkeys(key for key in keys if key not in _EMBEDDINGS))
    for start in range(0, len(missing), 128):
        batch = missing[start:start + 128]
        for key, vector in zip(batch, encoder.encode([key[1] for key in batch])):
            _EMBEDDINGS[key] = vector.copy()
    values = []
    for key in keys:
        values.append(_EMBEDDINGS[key])
        _EMBEDDINGS.move_to_end(key)
    _trim_embeddings()
    return np.stack(values)


def _saved_matrix(store: Path, key: bytes, shape: tuple[int, int]) -> Optional[np.ndarray]:
    """Read the stored vectors if they belong to exactly these labels and arrived whole."""
    size = shape[0] * shape[1] * 4
    with suppress(OSError), store.open("rb") as stream:
        if stream.read(len(key)) == key:
            payload = stream.read(size)
            if len(payload) == size and stream.read(33) == sha256(payload).digest():
                return np.frombuffer(payload, dtype="<f4").reshape(shape)
    return None


def _save_matrix(store: Path, key: bytes, values: np.ndarray) -> None:
    """Replace the stored vectors in one step. A failure only costs time in the next search."""
    temporary = None
    try:
        store.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=store.parent, delete=False) as stream:
            temporary = Path(stream.name)
            payload = values.astype("<f4", copy=False).tobytes()
            stream.write(key + payload + sha256(payload).digest())
        temporary.replace(store)
    except OSError:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _matrix(encoder: "LocalTextEncoder", docs: list[str], store: Optional[Path]) -> np.ndarray:
    """Return one row per label, keeping a large set in `store` across server restarts."""
    identity = tuple(sorted(encoder.identity.items()))
    dimension = getattr(encoder, "dimension", None)
    if (store is None or len(docs) < 32 or not dimension
            or all((identity, doc) in _EMBEDDINGS for doc in docs)):
        return _vectors(encoder, docs)
    key = digest_json([encoder.identity, docs]).encode("ascii")
    shape = (len(docs), dimension)
    values = _saved_matrix(store, key, shape)
    if values is not None:
        for doc, vector in zip(docs, values):
            _EMBEDDINGS[(identity, doc)] = vector.copy()
        _trim_embeddings()
        return values
    values = _vectors(encoder, docs)
    if values.dtype == np.float32 and values.shape == shape:
        _save_matrix(store, key, values)
    return values


def semantic(cards: Sequence[Card], query: str, store: Optional[Path] = None) -> list[int]:
    """Rank card positions with the locally cached text encoder."""
    from clipflow.picture.overlays.encoder import LocalTextEncoder

    with _ENCODE_LOCK:
        encoder = LocalTextEncoder()
        vector = encoder.encode([query])[0]
        scores = _matrix(encoder, [card.terms for card in cards], store) @ vector
    return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] >= 0.22]


def semantic_ready(cards: Sequence[Card], seconds: float, store: Optional[Path] = None) -> bool:
    """Load the text encoder in the background, waiting a limited time for it.

    The first search of an edit took 91 s, because the model loaded while transcription used
    every core.

    Returns:
        False while the model is still loading. True once the attempt ended, even if it failed.
    """
    global _warming

    def load() -> None:
        # The next ranked search repeats and reports any failure.
        with suppress(Exception):
            semantic(cards, "effect", store)

    if not cards:
        return True
    with _WARM_LOCK:
        if _warming is None:
            _warming = Thread(target=load, name="visual-encoder", daemon=True)
            _warming.start()
        thread = _warming
    thread.join(seconds)
    return not thread.is_alive()


def rank(cards: Sequence[Card], query: str, used: Sequence[str] = (), *, fast: bool = False,
         store: Optional[Path] = None) -> tuple[list[Card], str]:
    """Fuse the rankings by words and by meaning, keeping exact names first.

    Args:
        used: Keys already in the edit, ranked lower.
        fast: Rank by words only.
        store: File that keeps the vectors of a large catalog between runs.

    Returns:
        The matching cards and the name of the ranking that produced them.
    """
    exact = query.strip()
    query = exact.casefold()
    if not query or not cards:
        return list(cards), "browse" if not query else "empty"
    mode = "hybrid"
    try:
        words = _by_words(cards, query)
    except sqlite3.OperationalError:
        mode = "tokens+semantic"
        terms = set(_tokens(query))
        words = [i for i, card in enumerate(cards) if terms.intersection(card.terms.lower().split())]
    try:
        meaning = [] if fast else semantic(cards, query, store)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError):
        meaning = []
        fast = True
    if fast:
        mode = "bm25" if mode == "hybrid" else "tokens"
    scores: dict[int, float] = {}
    for hits in (words, meaning):
        for position, i in enumerate(hits[:40], 1):
            scores[i] = scores.get(i, 0) + 1 / (12 + position)
    for i, card in enumerate(cards):
        if card.key == exact:
            scores[i] = 2
        elif card.key.casefold() == query or card.title.casefold().replace("_", " ") == query.replace("_", " "):
            scores[i] = 1
        elif i in scores and card.key in used:
            scores[i] *= 0.6
    ordered = [cards[i] for i in sorted(scores, key=lambda j: (-scores[j], cards[j].key))]
    return ordered, mode


# The catalog page.

def _cards(ws: Workspace, types: Sequence[str], scope: Optional[str]) -> tuple[dict[str, dict], list[Card]]:
    """Describe local images and videos. `personal` is another name of the shared library."""
    wanted = "shared" if scope == "personal" else scope
    rows, cards = {}, []
    for row in entries(ws):
        route = "asset" if row["collection"] == "assets" else "overlay"
        if route in types and wanted in (None, row["scope"]):
            rows[row["asset_id"]] = row
            cards.append(Card(row["asset_id"], row["kind"], route, row["title"],
                              row.get("description", ""), tuple(row.get("tags", ()))))
    return rows, cards


def _describe(card: Card, row: dict) -> dict[str, Any]:
    item = dict(id=card.key, kind=card.route, media_type=row["kind"], name=card.title, scope=row["scope"], path=row["path"])
    for field in ("description", "tags", "source_provider", "license_verified", "blend_mode"):
        if field in row:
            item[field] = row[field]
    return item


def _sample(ws: Workspace, row: dict, position: int) -> Image.Image:
    """Draw the numbered name above two samples of the file."""
    tile = Image.new("RGB", _TILE, (20, 25, 36))
    ImageDraw.Draw(tile).text((8, 9), f"{position}. {row['kind']} / {row['title'][:48]}", fill=(151, 237, 213))
    with Image.open(BytesIO(inspect_overlay(ws, row["path"], 2)["sheets"][0])) as sheet:
        tile.paste(ImageOps.pad(sheet.convert("RGB"), (_TILE[0], _TILE[1] - _LABEL), color="#191c23"), (0, _LABEL))
    return tile


def _contact(tiles: list[Image.Image]) -> bytes:
    columns = min(2, len(tiles))
    sheet = Image.new("RGB", (columns * _TILE[0], -(-len(tiles) // columns) * _TILE[1]))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (index % columns * _TILE[0], index // columns * _TILE[1]))
    data = BytesIO()
    sheet.save(data, "JPEG", quality=91)
    return data.getvalue()


def _hint(images: bool, loading: bool) -> str:
    hint = "Place a match with clipflow.Edit.overlay(path, start_frame, duration_frames, blend_mode=...)."
    if not images:
        hint = "Look at the matches with images=true first. " + hint
    if loading:
        hint = ("Ranked by words only, because the meaning model is still loading. If nothing fits, search "
                "again later. " + hint)
    return hint


def catalog(ws: Workspace, intent: str = "", *, page: int = 1, limit: int = 6, used: Sequence[str] = (),
            images: bool = True, types: Optional[Sequence[AssetType]] = None, scope: Optional[Scope] = None,
            fast: bool = False, load_seconds: Optional[float] = None) -> dict:
    """Rank local media by an English description, decoding only the requested page.

    Args:
        used: Ids already in the edit, ranked lower.
        load_seconds: Longest wait for the text encoder before ranking by words alone. None waits for it.
    """
    intent = intent.strip()
    rows, cards = _cards(ws, types or ("asset", "overlay"), scope)
    store = ws.cache_path("visual-vectors-v1") if intent and not fast else None
    loading = bool(store and load_seconds is not None and not semantic_ready(cards, load_seconds, store))
    ranked, mode = rank(cards, intent, used, fast=fast or loading, store=store)
    start = (page - 1) * limit
    items: list[dict] = []
    tiles: list[Image.Image] = []
    for card in ranked[start : start + limit]:
        row = rows[card.key]
        item = _describe(card, row)
        if card.key in used:
            item["used"] = True
        if images:
            try:
                tiles.append(_sample(ws, row, len(items) + 1))
            except (ValueError, OSError, RuntimeError, IndexError, Image.DecompressionBombError):
                item["preview"] = "unavailable"
        items.append(item)
    return dict(
        **({"semantic": "loading"} if loading else {}),
        mode=mode, items=items, total=len(ranked),
        next_page=page + 1 if start + limit < len(ranked) else None,
        next=_hint(images, loading),
        sheets=[_contact(tiles)] if tiles else [],
    )
