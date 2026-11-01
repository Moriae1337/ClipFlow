"""Local lexical retrieval over versioned ready description observations."""

import json
import math
import re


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


def search_descriptions(connection, analysis_id, query, *, limit=6, recipe_id=None, min_duration=0):
    """Find latest ready shots in one analysis; lower BM25 ranks are better lexical matches.

    :param min_duration: Minimum raw candidate duration in source seconds, not inspected capacity.
    """
    terms = query_terms(query)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Search limit must be 1–50")
    if type(min_duration) not in (int, float) or not math.isfinite(min_duration) or min_duration < 0:
        raise ValueError("Minimum raw duration must be finite and nonnegative")
    if not terms:
        return []
    match = " AND ".join('"' + t + '"' for t in terms)
    rows = connection.execute(
        """SELECT d.shot_id,d.recipe_id,d.evidence_id,s.source_start,
        s.source_end,bm25(description_search),d.description_json,d.evidence_json
        FROM description_search JOIN shot_descriptions d ON d.rowid=description_search.rowid
        JOIN shots s ON s.shot_id=d.shot_id
        WHERE description_search MATCH ? AND s.analysis_id=? AND d.status='ready'
        AND (? IS NULL OR d.recipe_id=?) AND s.source_end-s.source_start>=?
        AND NOT EXISTS(SELECT 1 FROM shot_descriptions newer WHERE newer.shot_id=d.shot_id
            AND newer.status='ready' AND (? IS NULL OR newer.recipe_id=?) AND newer.rowid>d.rowid)
        ORDER BY bm25(description_search),d.shot_id,d.recipe_id,d.evidence_id LIMIT ?""",
        (match, analysis_id, recipe_id, recipe_id, min_duration, recipe_id, recipe_id, limit),
    ).fetchall()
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
