"""Optional ranked transcript browsing on one immutable source revision."""

import json
import unicodedata
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.application.editing.voice_selection import measure
from clipflow.catalog import LocalTextEncoder, SourceCatalog
from clipflow.dialogue.retrieval.context import get_context_window
from clipflow.dialogue.retrieval.lexical import compile_keyword_query
from clipflow.dialogue.speakers import validate_attribution
from clipflow.dialogue.store import find_segment_rows


class LineSearch(BaseModel):
    """Filter spoken lines and page results without changing transcript indices."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)
    query: Optional[str] = Field(default=None, min_length=1, max_length=512)
    mode: Literal["lexical", "literal", "semantic"] = "lexical"
    min_similarity: Optional[float] = Field(default=None, ge=-1, le=1)
    max_duration: Optional[float] = Field(default=None, gt=0)
    speaker_transcript: Optional[str] = Field(default=None, min_length=1)
    speaker_id: Optional[str] = Field(default=None, min_length=1)
    context: bool = False
    limit: int = Field(default=12, ge=1, le=50, strict=True)
    offset: int = Field(default=0, ge=0, strict=True)
    transcript_id: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_options(self):
        if self.mode in ("literal", "semantic") and not self.query:
            raise ValueError(f"{self.mode} search requires query")
        if self.mode != "semantic" and self.min_similarity is not None:
            raise ValueError("min_similarity requires semantic ranking")
        if self.speaker_id and not self.speaker_transcript:
            raise ValueError("speaker_id requires a speaker_transcript with voice assignments")
        return self


def _literal(text):
    """Compare contiguous text without relying on language-specific token boundaries."""
    folded = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("ʼ", "'")
    return " ".join(folded.split())


def rank_lines(result, search: LineSearch, analysis, revision, source_id, catalog, tail, gap):
    """Filter in source time before paging and attach only the returned hits' context."""
    if not revision or (search.transcript_id and search.transcript_id != revision):
        raise ValueError("Missing or changed transcript_id. Refresh find_lines.")
    rows = result["lines"]
    speakers = None
    if search.speaker_transcript:
        doc = json.loads(Path(search.speaker_transcript).read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not isinstance(doc.get("speaker_attribution"), dict):
            raise ValueError("Expected a speaker transcript with speaker_attribution")
        speakers = validate_attribution(doc["speaker_attribution"], analysis, source_id)
        if search.speaker_id and search.speaker_id not in {s.speaker_id for s in speakers.identities}:
            raise ValueError("Unknown speaker_id for this transcript")
        for row in rows:
            assignment = speakers.segments[row["line"]]
            row["speaker_ids"] = assignment.speaker_ids
            row["speaker_status"] = assignment.status
        if search.speaker_id:
            rows = [r for r in rows if r["speaker_status"] == "assigned"
                    and r["speaker_ids"] == [search.speaker_id]]
    if search.mode == "literal":
        needle = _literal(search.query)
        rows = [r for r in rows if needle in _literal(r["text"])]
    if search.query and search.mode == "lexical":
        match = compile_keyword_query(search.query)
        with SourceCatalog(Path(catalog)) as db:
            hits = find_segment_rows(db.connection, (revision,), match, limit=len(analysis.segments))
        by_index = {r["line"]: r for r in rows}
        rows = [by_index[h["segment_index"]] for h in hits if h["segment_index"] in by_index]
    if search.max_duration is not None:
        spans = measure(analysis, [dict(segments=[r["line"]]) for r in rows], tail, gap)
        rows = [r for r, span in zip(rows, spans) if span["duration"] <= search.max_duration + 1e-9]
    if search.mode == "semantic" and analysis.language.lower() != "en":
        raise ValueError("Local semantic ranking supports English transcripts. Use lexical search.")
    if search.mode == "semantic" and rows:
        vectors = LocalTextEncoder().encode([search.query, *(r["text"] for r in rows)])
        if len(vectors) != len(rows) + 1:
            raise ValueError("Semantic encoder returned incomplete line evidence")
        for row, similarity in zip(rows, vectors[1:] @ vectors[0]):
            row["similarity"] = float(similarity)
        if search.min_similarity is not None:
            rows = [r for r in rows if r["similarity"] >= search.min_similarity]
        rows.sort(key=lambda r: (-r["similarity"], r["line"]))
    stop = search.offset + search.limit
    page = rows[search.offset:stop]
    if search.context and page:
        with SourceCatalog(Path(catalog)) as db:
            for row in page:
                row["context"] = get_context_window(db.connection, revision, row["line"])
    result.update(lines=page, transcript_id=revision, total=len(rows),
                  next_offset=stop if stop < len(rows) else None)
    return speakers
