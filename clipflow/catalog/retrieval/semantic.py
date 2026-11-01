"""Cached local text vectors and rank-based fusion with lexical retrieval."""

import hashlib
import json
import math
from typing import Any

import numpy as np

from clipflow.catalog.retrieval.lexical import query_terms, search_descriptions
from clipflow.infrastructure.sqlite import atomic_write


def _normalized(vector, dimension):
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
    connection, analysis_id, query, encoder, *, limit=6, recipe_id=None, min_duration=0, min_similarity=0.30
):
    """Rank latest ready observations by cosine; scores do not verify identity or truth."""
    terms = query_terms(query)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Search limit must be 1–50")
    if type(min_duration) not in (int, float) or not math.isfinite(min_duration) or min_duration < 0:
        raise ValueError("Minimum duration must be finite and nonnegative")
    if (
        type(min_similarity) not in (int, float)
        or not math.isfinite(min_similarity)
        or not -1 <= min_similarity <= 1
    ):
        raise ValueError("Minimum similarity must be finite and between -1 and 1")
    if not terms:
        return []
    rows = connection.execute(
        """SELECT d.shot_id,d.recipe_id,d.evidence_id,s.source_start,
        s.source_end,d.description_json,d.evidence_json FROM shot_descriptions d
        JOIN shots s ON s.shot_id=d.shot_id WHERE s.analysis_id=? AND d.status='ready'
        AND (? IS NULL OR d.recipe_id=?) AND s.source_end-s.source_start>=?
        AND NOT EXISTS(SELECT 1 FROM shot_descriptions newer WHERE newer.shot_id=d.shot_id
            AND newer.status='ready' AND (? IS NULL OR newer.recipe_id=?) AND newer.rowid>d.rowid)
        ORDER BY d.shot_id""",
        (analysis_id, recipe_id, recipe_id, min_duration, recipe_id, recipe_id),
    ).fetchall()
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


def hybrid_search(
    connection, analysis_id, query, encoder, *, limit=6, recipe_id=None, min_duration=0, min_similarity=0.30
):
    """Fuse two ranked lists without treating BM25 and cosine as comparable scores."""
    lexical = search_descriptions(
        connection, analysis_id, query, limit=limit, recipe_id=recipe_id, min_duration=min_duration
    )
    semantic = semantic_search(
        connection,
        analysis_id,
        query,
        encoder,
        limit=limit,
        recipe_id=recipe_id,
        min_duration=min_duration,
        min_similarity=min_similarity,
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
    for item in combined.values():
        item["rank"] = -item["fusion_score"]
    return sorted(combined.values(), key=lambda h: (h["rank"], h["shot_id"]))[:limit]
