"""Synthetic catalog evidence shared by generation and retrieval tests."""

import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION
from tests.helpers.evidence import save_evidence_image


@pytest.fixture
def library(tmp_path):
    source, db = tmp_path / "source.mp4", tmp_path / "catalog.sqlite3"
    source.write_bytes(b"source")
    candidates = [CandidateSegment(asset_id="s", file_path=str(source), source_start=i * 2,
                                  source_end=i * 2 + 2) for i in range(3)]
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        for i, shot in enumerate(snapshot["shots"]):
            evidence = {**save_evidence_image(tmp_path, f"image{i}".encode()),
                        "sample_times": [i * 2 + .1], "source_range": [i * 2, i * 2 + 2],
                        "mime_type": "image/jpeg"}
            row = catalog.prepare_description(shot["shot_id"], {"model": "test"}, evidence)
            catalog.finish_description(row["key"], description={
                "subject": "Blond man <script>", "action": "Raises hand",
                "final_visible_state": "Hand up", "action_completion": "uncertain", "uncertainty": ""})
    return source, db, tmp_path / "sequence.json", snapshot
