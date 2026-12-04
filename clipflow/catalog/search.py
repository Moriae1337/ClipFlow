"""Local lexical and semantic retrieval over versioned ready description observations."""

import hashlib
import json
import math
import re
from typing import Any, Optional, Sequence

from clipflow.infrastructure.sqlite import atomic_write

_SQLITE_IN_CHUNK = 900
# A still picture plays like a photo: it loses a little rank, never its place in the results.
MOTION_VOTE_WEIGHT = 0.5
# Live 1f7d7f7d: fight needs took calm shots; the outline now says which needs want movement.
MOTION_VOTE_SCALE = dict(action=2.0, any=1.0, calm=0.0)
# Live 73b64c1c: talking shots between lines still won at half a search vote.
TALKING_VOTE_SCALE = 4.0
# Text hits gathered per kept hit: movement and quiet votes may lift a strong shot from below the text top
# (live dc2b4b95: action candidates rose from the 68th to the 82nd motion percentile of their chapter).
SEARCH_WIDTH = 3
# The most hits one description or embedding search returns.
MAX_SEARCH_LIMIT = 50


def _normalize_shot_scope(shot_ids: Optional[Sequence[str]]) -> Optional[tuple]:
    """Validate optional shot-ID scope without loading SQLite or splitting strings."""
    if shot_ids is None:
        return None
    if isinstance(shot_ids, (str, bytes)):
        raise ValueError("shot_ids must be a sequence of shot IDs, not a string")
    scoped = []
    seen = set()
    for shot_id in shot_ids:
        if not isinstance(shot_id, str) or not shot_id.strip():
            raise ValueError("Scoped shot_ids must contain nonempty strings")
        if shot_id not in seen:
            seen.add(shot_id)
            scoped.append(shot_id)
    return tuple(scoped)


def query_terms(query):
    """Compile bounded plain text to terms rather than accepting FTS operators."""
    if not isinstance(query, str) or not query.strip() or len(query) > 512:
        raise ValueError("Search query must contain 1–512 characters")
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query)))
    if len(terms) > 16 or any(len(t) > 64 for t in terms):
        raise ValueError("Search supports at most 16 terms of at most 64 characters")
    return terms


def _index_values(row):
    rowid, shot_id, recipe_id, evidence_id, payload = row
    description = json.loads(payload)
    return (
        rowid,
        shot_id,
        recipe_id,
        evidence_id,
        *(
            description.get(field, "") if isinstance(description.get(field, ""), str) else ""
            for field in ("subject", "action", "final_visible_state")
        ),
    )


def index_ready_description(connection, key):
    """Update one ready observation's index inside the caller's publication transaction."""
    row = connection.execute(
        """SELECT rowid,shot_id,recipe_id,evidence_id,description_json
        FROM shot_descriptions WHERE shot_id=? AND recipe_id=? AND evidence_id=? AND status='ready'""",
        tuple(key),
    ).fetchone()
    if row is None:
        raise ValueError("Only ready descriptions can be indexed")
    connection.execute("DELETE FROM description_search WHERE rowid=?", (row[0],))
    connection.execute(
        "INSERT INTO description_search(rowid,shot_id,recipe_id,evidence_id,subject,action,final_state) VALUES(?,?,?,?,?,?,?)",
        _index_values(row),
    )


def rebuild_description_index(connection):
    """Rebuild all ready observations within the caller's transaction."""
    rows = connection.execute("""SELECT rowid,shot_id,recipe_id,evidence_id,description_json
        FROM shot_descriptions WHERE status='ready'""").fetchall()
    connection.execute("DELETE FROM description_search")
    connection.executemany(
        "INSERT INTO description_search(rowid,shot_id,recipe_id,evidence_id,subject,action,final_state) VALUES(?,?,?,?,?,?,?)",
        [_index_values(row) for row in rows],
    )


def check_description_index(connection):
    """Compare indexed identity and text with authoritative ready records."""
    expected = {
        _index_values(row)
        for row in connection.execute("""SELECT rowid,shot_id,
        recipe_id,evidence_id,description_json FROM shot_descriptions WHERE status='ready'""")
    }
    actual = set(
        connection.execute(
            "SELECT rowid,shot_id,recipe_id,evidence_id,subject,action,final_state FROM description_search"
        )
    )
    return {
        "consistent": expected == actual,
        "ready_observations": len(expected),
        "indexed_observations": len(actual),
    }


def search_descriptions(
    connection, analysis_id, query, *, limit=6, recipe_id=None, min_duration=0, shot_ids=None
):
    """Find latest ready shots in one analysis; lower BM25 ranks are better lexical matches.

    :param min_duration: Minimum raw candidate duration in source seconds, not inspected capacity.
    :param shot_ids: Optional shot-ID scope applied before ranking and LIMIT.
    """
    terms = query_terms(query)
    if type(limit) is not int or not 1 <= limit <= MAX_SEARCH_LIMIT:
        raise ValueError("Search limit must be 1–50")
    if type(min_duration) not in (int, float) or not math.isfinite(min_duration) or min_duration < 0:
        raise ValueError("Minimum raw duration must be finite and nonnegative")
    scoped_ids = _normalize_shot_scope(shot_ids)
    if not terms or scoped_ids == ():
        return []
    match = " AND ".join('"' + t + '"' for t in terms)
    base_sql = """SELECT d.shot_id,d.recipe_id,d.evidence_id,s.source_start,
        s.source_end,bm25(description_search),d.description_json,d.evidence_json
        FROM description_search JOIN shot_descriptions d ON d.rowid=description_search.rowid
        JOIN shots s ON s.shot_id=d.shot_id
        WHERE description_search MATCH ? AND s.analysis_id=? AND d.status='ready'
        AND (? IS NULL OR d.recipe_id=?) AND s.source_end-s.source_start>=?
        AND NOT EXISTS(SELECT 1 FROM shot_descriptions newer WHERE newer.shot_id=d.shot_id
            AND newer.status='ready' AND (? IS NULL OR newer.recipe_id=?) AND newer.rowid>d.rowid)"""
    base_params = (match, analysis_id, recipe_id, recipe_id, min_duration, recipe_id, recipe_id)
    order_limit = " ORDER BY bm25(description_search),d.shot_id,d.recipe_id,d.evidence_id LIMIT ?"
    if scoped_ids is None:
        rows = connection.execute(base_sql + order_limit, (*base_params, limit)).fetchall()
    else:
        rows = []
        for offset in range(0, len(scoped_ids), _SQLITE_IN_CHUNK):
            chunk = scoped_ids[offset : offset + _SQLITE_IN_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            rows.extend(
                connection.execute(
                    base_sql + f" AND s.shot_id IN ({placeholders})" + order_limit,
                    (*base_params, *chunk, limit),
                ).fetchall()
            )
        rows.sort(key=lambda row: (row[5], row[0], row[1], row[2]))
        rows = rows[:limit]
    return [
        {
            "shot_id": sid,
            "description_key": [sid, rid, eid],
            "source_start": start,
            "source_end": end,
            "duration": end - start,
            "rank": rank,
            "matched_terms": terms,
            "description": json.loads(description),
            "evidence": json.loads(evidence),
        }
        for sid, rid, eid, start, end, rank, description, evidence in rows
    ]


def _normalized(vector, dimension):
    import numpy as np

    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (dimension,) or not np.isfinite(vector).all():
        raise ValueError("Embedding must have the declared dimension and finite values")
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Embedding must have nonzero finite length")
    return vector / norm


def cached_embeddings(connection, encoder, texts):
    """Reuse exact model/text identities; repair malformed cached vectors locally."""
    recipe = json.dumps(encoder.identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    model_key = hashlib.sha256(recipe.encode()).hexdigest()
    hashes = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    vectors, missing = {}, {}
    for digest, text in zip(hashes, texts):
        if digest in vectors or digest in missing:
            continue
        row = connection.execute(
            "SELECT dimension,vector_json FROM text_embeddings WHERE model_key=? AND text_hash=?",
            (model_key, digest),
        ).fetchone()
        if row is not None:
            try:
                if row[0] != encoder.dimension:
                    raise ValueError("Cached embedding dimension changed")
                vectors[digest] = _normalized(json.loads(row[1]), encoder.dimension)
                continue
            except (ValueError, TypeError):
                pass
        missing[digest] = text
    if missing:
        encoded = encoder.encode(list(missing.values()))
        if len(encoded) != len(missing):
            raise ValueError("Encoder returned an incomplete embedding batch")
        prepared = [_normalized(v, encoder.dimension) for v in encoded]
        with atomic_write(connection):
            connection.execute("INSERT OR IGNORE INTO embedding_models VALUES(?,?)", (model_key, recipe))
            for digest, vector in zip(missing, prepared):
                connection.execute(
                    "INSERT OR REPLACE INTO text_embeddings VALUES(?,?,?,?)",
                    (model_key, digest, encoder.dimension, json.dumps(vector.tolist(), allow_nan=False)),
                )
                vectors[digest] = vector
    return [vectors[digest] for digest in hashes]


def semantic_search(
    connection,
    analysis_id,
    query,
    encoder,
    *,
    limit=6,
    recipe_id=None,
    min_duration=0,
    min_similarity=0.30,
    shot_ids=None,
):
    """Rank latest ready observations by cosine; scores do not verify identity or truth."""
    import numpy as np

    terms = query_terms(query)
    if type(limit) is not int or not 1 <= limit <= MAX_SEARCH_LIMIT:
        raise ValueError("Search limit must be 1–50")
    if type(min_duration) not in (int, float) or not math.isfinite(min_duration) or min_duration < 0:
        raise ValueError("Minimum duration must be finite and nonnegative")
    if (
        type(min_similarity) not in (int, float)
        or not math.isfinite(min_similarity)
        or not -1 <= min_similarity <= 1
    ):
        raise ValueError("Minimum similarity must be finite and between -1 and 1")
    scoped_ids = _normalize_shot_scope(shot_ids)
    if not terms or scoped_ids == ():
        return []
    base_sql = """SELECT d.shot_id,d.recipe_id,d.evidence_id,s.source_start,
        s.source_end,d.description_json,d.evidence_json FROM shot_descriptions d
        JOIN shots s ON s.shot_id=d.shot_id WHERE s.analysis_id=? AND d.status='ready'
        AND (? IS NULL OR d.recipe_id=?) AND s.source_end-s.source_start>=?
        AND NOT EXISTS(SELECT 1 FROM shot_descriptions newer WHERE newer.shot_id=d.shot_id
            AND newer.status='ready' AND (? IS NULL OR newer.recipe_id=?) AND newer.rowid>d.rowid)"""
    base_params = (analysis_id, recipe_id, recipe_id, min_duration, recipe_id, recipe_id)
    if scoped_ids is None:
        rows = connection.execute(base_sql + " ORDER BY d.shot_id", base_params).fetchall()
    else:
        rows = []
        for offset in range(0, len(scoped_ids), _SQLITE_IN_CHUNK):
            chunk = scoped_ids[offset : offset + _SQLITE_IN_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            rows.extend(
                connection.execute(
                    base_sql + f" AND s.shot_id IN ({placeholders})", (*base_params, *chunk)
                ).fetchall()
            )
        rows.sort(key=lambda row: row[0])
    if not rows:
        return []
    descriptions = [json.loads(row[5]) for row in rows]
    texts = [
        "\n".join(d.get(field, "") for field in ("subject", "action", "final_visible_state"))
        for d in descriptions
    ]
    # ponytail: exact NumPy scan fits small catalogs; measure before adding an ANN index.
    vectors = cached_embeddings(connection, encoder, texts)
    query_vector = cached_embeddings(connection, encoder, [query.strip()])[0]
    hits = []
    for row, description, vector in zip(rows, descriptions, vectors):
        similarity = float(np.clip(np.dot(vector, query_vector), -1, 1))
        if similarity < min_similarity:
            continue
        sid, rid, eid, start, end, _, evidence = row
        hits.append(
            {
                "shot_id": sid,
                "description_key": [sid, rid, eid],
                "source_start": start,
                "source_end": end,
                "duration": end - start,
                "rank": -similarity,
                "matched_terms": [],
                "description": description,
                "evidence": json.loads(evidence),
                "retrieval": "semantic",
                "semantic_similarity": similarity,
            }
        )
    return sorted(hits, key=lambda h: (h["rank"], h["shot_id"]))[:limit]


def _motion_scores(connection, shot_ids: list) -> dict:
    """Return shot_id -> measured motion (0 still, 1 high); shots without a score are omitted."""
    scores = {}
    for i in range(0, len(shot_ids), _SQLITE_IN_CHUNK):
        chunk = shot_ids[i : i + _SQLITE_IN_CHUNK]
        rows = connection.execute(
            f"SELECT shot_id, candidate_json FROM shots WHERE shot_id IN ({','.join('?' * len(chunk))})", chunk
        )
        for sid, candidate in rows:
            score = json.loads(candidate).get("motion_score")
            if score is not None:
                scores[sid] = score
    return scores


def _add_vote(combined: dict, value: dict, scale: float = 1.0) -> None:
    """Add a weak rank vote, lower value first; equal values share a position."""
    positions = {v: i for i, v in enumerate(sorted(set(value.values())), 1)}
    for sid, item in combined.items():
        item["fusion_score"] += scale * MOTION_VOTE_WEIGHT / (60 + positions[value[sid]])


def hybrid_search(
    connection,
    analysis_id,
    query,
    encoder,
    *,
    limit=6,
    recipe_id=None,
    min_duration=0,
    min_similarity=0.30,
    shot_ids=None,
    demote=None,
    motion="any",
):
    """Fuse two ranked lists without treating BM25 and cosine as comparable scores.

    :param demote: Optional shot_id -> 0..1 share of an unwanted trait; lower shares rank a little higher.
    :param motion: ``action``, ``any`` or ``calm``: how much measured movement counts.
    """
    lexical = search_descriptions(
        connection,
        analysis_id,
        query,
        limit=min(limit * SEARCH_WIDTH, MAX_SEARCH_LIMIT),
        recipe_id=recipe_id,
        min_duration=min_duration,
        shot_ids=shot_ids,
    )
    semantic = semantic_search(
        connection,
        analysis_id,
        query,
        encoder,
        limit=min(limit * SEARCH_WIDTH, MAX_SEARCH_LIMIT),
        recipe_id=recipe_id,
        min_duration=min_duration,
        min_similarity=min_similarity,
        shot_ids=shot_ids,
    )
    combined: dict[str, dict[str, Any]] = {}
    for method, hits in (("lexical", lexical), ("semantic", semantic)):
        for position, hit in enumerate(hits, 1):
            item = combined.setdefault(
                hit["shot_id"],
                {
                    **hit,
                    "retrieval": "hybrid",
                    "fusion_score": 0.0,
                    "lexical_rank": None,
                    "semantic_similarity": None,
                },
            )
            item["fusion_score"] += 1 / (60 + position)
            if method == "lexical":
                item.update(lexical_rank=hit["rank"], matched_terms=hit["matched_terms"])
            else:
                item["semantic_similarity"] = hit["semantic_similarity"]
    moving = _motion_scores(connection, list(combined))
    _add_vote(combined, {s: -moving.get(s, 0.5) for s in combined}, MOTION_VOTE_SCALE[motion])
    if demote:
        # Quiet first: a talking mouth without its sound loses rank, never its place;
        # a line's own moment (negative share) keeps its small lift.
        _add_vote(combined, {s: max(demote.get(s, 0.0), 0.0) for s in combined}, TALKING_VOTE_SCALE)
        _add_vote(combined, {s: min(demote.get(s, 0.0), 0.0) for s in combined})
    for item in combined.values():
        item["rank"] = -item["fusion_score"]
    return sorted(combined.values(), key=lambda h: (h["rank"], h["shot_id"]))[:limit]
