"""Application organization must preserve paid-request identities and lightweight values."""

import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard


def test_application_catalog_schemas_prompts_and_version_are_unchanged():
    models = importlib.import_module("clipflow.application.catalog.models")
    prompts = importlib.import_module("clipflow.application.catalog.prompts")
    constants = importlib.import_module("clipflow.application.sources.constants")
    expected = json.loads(
        (Path(__file__).parent / "fixtures/application_refactor_contract.json").read_text(encoding="utf-8")
    )
    assert {name: getattr(models, name).model_json_schema() for name in expected["schemas"]} == expected[
        "schemas"
    ]
    assert {name: getattr(prompts, name) for name in expected["prompts"]} == expected["prompts"]
    assert constants.SOURCE_ANALYSIS_VERSION == expected["source_analysis_version"]
    assert all(getattr(models, name).__module__ == models.__name__ for name in expected["schemas"])


def test_application_catalog_values_and_validation_import_without_media():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.application.catalog.models import SequenceOutline, AssemblyDecision
from clipflow.application.catalog.validation import validate_sequence_outline, can_fill_distinct_parts
assert not any(name in sys.modules for name in ('cv2', 'librosa', 'torch', 'google.genai', 'sentence_transformers'))
assert 'clipflow.catalog.storage.store' not in sys.modules
""",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_application_has_grouped_canonical_operations_without_flat_redirects():
    owners = {
        "sources.indexing": "index_source",
        "sources.descriptions": "describe_source",
        "sources.search": "search_source",
        "catalog.planning.outline": "outline_source",
        "catalog.retrieval.service": "retrieve_outline",
        "catalog.planning.assembly": "assemble_outline",
        "catalog.timing.service": "time_sequence",
        "catalog.edit": "catalog_edit",
        "catalog.cache": "cached_catalog_request",
        "catalog.retrieval.verification": "verify_search_pool",
    }
    for suffix, operation in owners.items():
        module = importlib.import_module("clipflow.application." + suffix)
        assert getattr(module, operation).__module__ == module.__name__
    root = Path(__file__).parents[1] / "clipflow/application"
    for old in (
        "index_source",
        "describe_source",
        "search_source",
        "sequence_outline",
        "sequence_source",
        "retrieved_sequence",
        "retrieve_outline",
        "assemble_outline",
        "time_sequence",
        "sequence_pacing",
        "catalog_edit",
        "verify_search",
    ):
        assert not (root / (old + ".py")).exists()


def test_application_operation_signatures_are_preserved():
    expected = json.loads(
        (Path(__file__).parent / "fixtures/application_refactor_contract.json").read_text(encoding="utf-8")
    )
    modules = {
        "sequence_source": "planning.preview",
        "retrieved_sequence": "retrieval.preview",
        "sequence_outline": "planning.outline",
        "assemble_outline": "planning.assembly",
    }
    for original, signature in expected["signatures"].items():
        owner, name = original.split(".")
        suffix = (
            "validation"
            if name in ("validate_sequence_outline", "can_fill_distinct_parts")
            else "retrieval.evidence"
            if name in ("_observations", "prepare_retrieval_batch")
            else modules[owner]
        )
        module = importlib.import_module("clipflow.application.catalog." + suffix)
        assert str(inspect.signature(getattr(module, name))) == signature


def test_application_cache_key_matches_the_original_owner(tmp_path):
    from clipflow.application.catalog.cache import cached_catalog_request
    from clipflow.application.catalog.models import SequenceOutline
    from clipflow.application.catalog.prompts import OUTLINE_PROMPT

    expected = json.loads(
        (Path(__file__).parent / "fixtures/application_refactor_contract.json").read_text(encoding="utf-8")
    )["cache_fixture"]

    class Provider:
        name, model = expected["provider"], expected["model"]
        calls = 0

        def generate(self, request):
            self.calls += 1
            return "{}"

    provider = Provider()
    request = ModelRequest(
        OUTLINE_PROMPT,
        expected["storyboard"],
        [SceneCard(0, bytes.fromhex(expected["image_bytes_hex"]), "image/jpeg")],
        SequenceOutline,
    )
    _, first = cached_catalog_request(tmp_path, request, provider, expected["namespace"])
    _, second = cached_catalog_request(tmp_path, request, provider, expected["namespace"])
    assert first["cache_key"] == second["cache_key"] == expected["cache_key"]
    assert first["model_dispatches"] == 1 and second["model_dispatches"] == 0
    assert provider.calls == 1
