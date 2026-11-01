"""Durable catalog preparation preserves identities and transaction boundaries."""

import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

from clipflow.catalog import SourceCatalog


def test_catalog_frozen_identities_migrations_and_signatures():
    from clipflow.catalog import payloads
    from clipflow.infrastructure import migrations

    expected = json.loads(
        (Path(__file__).parent / "fixtures" / "catalog_refactor_contract.json").read_text(encoding="utf-8")
    )
    assert {str(k): list(v.statements) for k, v in migrations.MIGRATIONS.items() if k <= 4} == expected[
        "migrations"
    ]
    for example in expected["identities"]:
        assert payloads.encode_json(example["input"]) == example["json"]
        assert payloads.payload_identity(example["input"]) == example["identity"]
    assert {
        name: str(inspect.signature(getattr(SourceCatalog, name))) for name in expected["signatures"]
    } == expected["signatures"]


def test_payload_preparation_and_fingerprint_have_canonical_owners():
    from clipflow.catalog import cache, fingerprint_source, payloads
    from clipflow.catalog.storage.store import fingerprint_source as supported_store_export

    assert fingerprint_source is cache.fingerprint_source
    assert supported_store_export is fingerprint_source
    assert payloads.prepare_candidates.__module__ == payloads.__name__
    assert payloads.prepare_motion_profiles.__module__ == payloads.__name__
    assert payloads.validate_description_result.__module__ == payloads.__name__


def test_catalog_preparation_does_not_load_storage_or_optional_models():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.catalog import fingerprint_source
from clipflow.catalog.payloads import prepare_candidates, prepare_motion_profiles
assert 'clipflow.catalog.storage.store' not in sys.modules
assert not any(name in sys.modules for name in ('sqlite3', 'numpy', 'torch', 'cv2'))
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_raw_response_batch_rolls_back_when_any_key_is_missing(tmp_path):
    from clipflow.contracts.media import CandidateSegment

    source = tmp_path / "source.mp4"
    source.write_bytes(b"offline-source")
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        snapshot = catalog.import_source(
            source,
            [CandidateSegment(asset_id="v", file_path=str(source), source_start=0, source_end=2)],
            analysis_version="v1",
        )
        key = catalog.prepare_description(snapshot["shots"][0]["shot_id"], {"model": "offline"}, {})["key"]
        with pytest.raises(ValueError, match="pending description"):
            catalog.save_description_responses([key, ["missing", "recipe", "evidence"]], "raw batch")
        row = catalog.get_description(key)
        assert row["raw_response"] is None
        assert row["response_index"] is None and row["response_ids"] is None
