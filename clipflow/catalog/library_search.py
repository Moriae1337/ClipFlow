"""Bounded source-balanced lexical retrieval from the preferred library snapshots."""

import json

from clipflow.catalog.search import query_terms
from clipflow.contracts.source_analysis import WINDOW_ANALYSIS_ALGORITHM

# One published analysis per source. A direct import has no queue manifest.
_SCOPE = """WITH scope AS (
 SELECT a.analysis_id,a.source_id,a.version,p.path FROM sources p
 JOIN analyses a ON a.source_id=p.source_id AND a.version=COALESCE(
   (SELECT v.version FROM analyses v WHERE v.source_id=p.source_id AND v.version=?),
   (SELECT j.analysis_version FROM indexing_jobs j JOIN window_manifests USING(job_id)
    WHERE j.source_id=p.source_id AND j.status='succeeded' ORDER BY j.job_id LIMIT 1),
   (SELECT w.version FROM analyses w WHERE w.source_id=p.source_id AND w.version LIKE ?
    ORDER BY w.rowid LIMIT 1)
 )
)"""


def _scope_params(preferred_version):
    return preferred_version, WINDOW_ANALYSIS_ALGORITHM + "-%"


def preferred_analysis_version(connection, source_id, preferred_version):
    """Select the same published version used for coverage and library search."""
    row = connection.execute(
        _SCOPE + " SELECT version FROM scope WHERE source_id=?",
        (*_scope_params(preferred_version), source_id),
    ).fetchone()
    return row[0] if row else None


def library_coverage(connection, legacy_version):
    """Count indexed shots and latest ready coverage, without claiming files are usable."""
    row = connection.execute(
        _SCOPE
        + """ SELECT COUNT(DISTINCT scope.source_id),COUNT(s.shot_id),
        COALESCE(SUM(EXISTS(SELECT 1 FROM shot_descriptions d
        WHERE d.shot_id=s.shot_id AND d.status='ready')),0)
        FROM scope LEFT JOIN shots s USING(analysis_id)""",
        _scope_params(legacy_version),
    ).fetchone()
    return dict(zip(("indexed_sources", "total_shots", "ready_shots"), row))


def search_library_descriptions(connection, query, legacy_version, *, limit=32):
    """Return first matches across sources before second matches from any source.

    FTS rank is lexical relevance, never a probability or a visual verification.
    Only the latest ready observation of each shot participates.
    """
    terms = query_terms(query)
    if type(limit) is not int or not 1 <= limit <= 65:
        raise ValueError("Library search limit must be 1–65")
    if not terms:
        return []
    rows = connection.execute(
        _SCOPE
        + """, matches AS MATERIALIZED (
        SELECT scope.source_id,scope.path,scope.analysis_id,scope.version,s.shot_id,
        s.candidate_json,d.recipe_id,d.evidence_id,d.description_json,d.evidence_json,
        bm25(description_search) AS score
        FROM description_search JOIN shot_descriptions d ON d.rowid=description_search.rowid
        JOIN shots s USING(shot_id) JOIN scope USING(analysis_id)
        WHERE description_search MATCH ? AND d.status='ready'
        AND NOT EXISTS(SELECT 1 FROM shot_descriptions newer WHERE newer.shot_id=d.shot_id
            AND newer.status='ready' AND newer.rowid>d.rowid)
    ), balanced AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY source_id ORDER BY score,shot_id) AS n
        FROM matches)
        SELECT source_id,path,analysis_id,version,shot_id,candidate_json,recipe_id,evidence_id,
        description_json,evidence_json,score FROM balanced ORDER BY n,score,source_id,shot_id LIMIT ?""",
        (*_scope_params(legacy_version), " AND ".join('"' + t + '"' for t in terms), limit),
    ).fetchall()
    return [
        dict(
            source_id=sid,
            source_path=path,
            analysis_id=aid,
            analysis_version=version,
            shot_id=shot,
            candidate={**json.loads(candidate), "asset_id": sid, "file_path": path},
            description_key=[shot, recipe, evidence_id],
            description=json.loads(description),
            evidence=json.loads(evidence),
            rank=rank,
        )
        for sid, path, aid, version, shot, candidate, recipe, evidence_id, description, evidence, rank in rows
    ]
