"""Application organization must preserve paid-request identities and lightweight values."""

import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard


def test_application_catalog_schemas_only_add_optional_ramp_and_keep_prompts_and_version():
    models = importlib.import_module("clipflow.application.editing.models")
    prompts = importlib.import_module("clipflow.application.editing.prompts")
    constants = importlib.import_module("clipflow.application.sources.constants")
    expected = json.loads(
        (Path(__file__).parent / "fixtures/application_refactor_contract.json").read_text(encoding="utf-8")
    )
    for name in ("SequenceNeed", "SequenceNeeds", "SequenceChapter", "SequenceOutline"):
        schema = expected["schemas"][name]
        schema.setdefault("$defs", {})["Ramp"] = expected["ramp_schema"]
        need = schema if name == "SequenceNeed" else schema["$defs"]["SequenceNeed"]
        need["properties"]["ramp"] = {"anyOf": [{"$ref": "#/$defs/Ramp"}, {"type": "null"}], "default": None}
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
from clipflow.application.editing.models import SequenceOutline, AssemblyDecision
from clipflow.application.editing.validation import validate_sequence_outline, can_fill_distinct_parts
assert not any(name in sys.modules for name in ('cv2', 'librosa', 'torch', 'google.genai', 'sentence_transformers'))
assert 'clipflow.catalog.store' not in sys.modules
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
        "editing.planning": "outline_source",
        "editing.retrieval": "retrieve_outline",
        "editing.timing": "time_sequence",
        "editing.edit": "catalog_edit",
        "editing.cache": "cached_catalog_request",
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
        "sequence_source": "planning",
        "retrieved_sequence": "retrieval",
        "sequence_outline": "planning",
        "assemble_outline": "planning",
    }
    for original, signature in expected["signatures"].items():
        owner, name = original.split(".")
        suffix = (
            "validation"
            if name in ("validate_sequence_outline", "can_fill_distinct_parts")
            else "retrieval"
            if name == "prepare_retrieval_batch"
            else modules[owner]
        )
        module = importlib.import_module("clipflow.application.editing." + suffix)
        actual = inspect.signature(getattr(module, name))
        if name == "assemble_outline":
            workers = actual.parameters["scene_workers"]
            assert workers.kind is inspect.Parameter.KEYWORD_ONLY
            assert workers.default == 1
            window = actual.parameters["music_window"]
            assert window.kind is inspect.Parameter.KEYWORD_ONLY and window.default is None
            verdicts = actual.parameters["verdicts"]
            assert verdicts.kind is inspect.Parameter.KEYWORD_ONLY and verdicts.default == ("confirmed",)
            auto = actual.parameters["auto_select"]
            assert auto.kind is inspect.Parameter.KEYWORD_ONLY and auto.default is False
            actual = actual.replace(parameters=[
                parameter for parameter in actual.parameters.values()
                if parameter.name not in ("scene_workers", "music_window", "verdicts", "auto_select")
            ])
        if name == "outline_source":
            grid = actual.parameters["beat_grid"]
            assert grid.kind is inspect.Parameter.KEYWORD_ONLY and grid.default is None
            actual = actual.replace(parameters=[p for p in actual.parameters.values() if p.name != "beat_grid"])
        assert str(actual) == signature


def test_application_cache_keeps_original_and_ramp_requests_separate(tmp_path):
    from clipflow.application.editing.cache import cached_catalog_request
    from clipflow.application.editing.models import SequenceOutline
    from clipflow.application.editing.prompts import OUTLINE_PROMPT

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/application_refactor_contract.json").read_text(encoding="utf-8")
    )
    expected = fixture["cache_fixture"]

    class OriginalOutline:
        @staticmethod
        def model_json_schema():
            return fixture["schemas"]["SequenceOutline"]

    class Provider:
        name, model = expected["provider"], expected["model"]
        calls = 0

        def generate(self, request):
            self.calls += 1
            return "{}"

    provider = Provider()
    for schema, key in ((OriginalOutline, "cache_key"), (SequenceOutline, "cache_key_with_ramp")):
        request = ModelRequest(
            OUTLINE_PROMPT,
            expected["storyboard"],
            [SceneCard(0, bytes.fromhex(expected["image_bytes_hex"]), "image/jpeg")],
            schema,
        )
        _, first = cached_catalog_request(tmp_path, request, provider, expected["namespace"])
        _, second = cached_catalog_request(tmp_path, request, provider, expected["namespace"])
        assert first["cache_key"] == second["cache_key"] == expected[key]
        assert first["model_dispatches"] == 1 and second["model_dispatches"] == 0
    assert provider.calls == 2


def test_top_level_package_facade_and_lightweight_imports():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import clipflow
assert not any(name in sys.modules for name in ('cv2', 'librosa', 'torch', 'google.genai', 'sentence_transformers'))
assert clipflow.__version__ == "0.0.1"
assert clipflow.EditPlan.__name__ == "EditPlan"
assert clipflow.CandidateSegment.__name__ == "CandidateSegment"
assert callable(clipflow.generate_edit)
assert not hasattr(clipflow, "create_edit")
assert callable(clipflow.catalog_edit)
try:
    _ = clipflow.non_existent_attribute
    raise AssertionError("Should have raised AttributeError")
except AttributeError:
    pass
""",
        ],
        text=True,
        capture_output=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


