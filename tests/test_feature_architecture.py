"""Executable boundaries of the feature-based modular monolith."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

FEATURES = {"dialogue", "music", "scenes", "planning", "rendering"}
LEGACY_PACKAGES = {"clipflow.core", "clipflow.adapters", "clipflow.render", "clipflow.application.planning"}


def _module_name(path, root):
    parts = path.relative_to(root).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(("clipflow", *parts))


def _architecture_violations(source, module, aliases):
    package = module.rpartition(".")[0]
    owner = module.split(".")[1] if "." in module else ""
    violations = []
    for node in ast.walk(ast.parse(source)):
        references = []
        if isinstance(node, ast.Import):
            references = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
            if base:
                references = [base, *[f"{base}.{item.name}" for item in node.names]]
        elif isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name) and node.func.id == "import_module"
            or isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "importlib" and node.func.attr == "import_module"
        ):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                references = [node.args[0].value]
        for reference in references:
            if any(reference == alias or reference.startswith(alias + ".") for alias in aliases | LEGACY_PACKAGES):
                violations.append(f"{node.lineno}: legacy {reference}")
            parts = reference.split(".")
            if len(parts) < 2 or parts[0] != "clipflow":
                continue
            target = parts[1]
            if owner in FEATURES and target in FEATURES and target != owner and "adapters" in parts[2:]:
                violations.append(f"{node.lineno}: foreign adapter {reference}")
            if owner == "contracts" and target != "contracts":
                violations.append(f"{node.lineno}: contract dependency {reference}")
            # The retained cache facade explicitly composes feature caches during migration.
            if owner == "infrastructure" and target in FEATURES and module != "clipflow.infrastructure.cache":
                violations.append(f"{node.lineno}: feature dependency {reference}")
    return violations


@pytest.mark.parametrize("module,source,reason", [
    ("clipflow.planning.example", "from ..dialogue.adapters import transcription", "foreign adapter"),
    ("clipflow.planning.example", "from clipflow.cli import main", "legacy"),
    ("clipflow.planning.example", "from clipflow.core.planner import build_plan", "legacy"),
    ("clipflow.planning.example", "import importlib; importlib.import_module('clipflow.cli')", "legacy"),
    ("clipflow.contracts.example", "from clipflow.scenes.models import SceneCard", "contract dependency"),
    ("clipflow.infrastructure.example", "from clipflow.scenes import create_scene_cards", "feature dependency"),
])
def test_architecture_policy_rejects_absolute_and_relative_violations(module, source, reason):
    aliases = {"clipflow.cli"}
    assert any(reason in issue for issue in _architecture_violations(source, module, aliases))


@pytest.mark.parametrize("module,source", [
    ("clipflow.planning.example", "from ..music.models import CutGrid"),
    ("clipflow.planning.example", "from clipflow.scenes import compute_visual_focus_features"),
    ("clipflow.bootstrap", "from clipflow.dialogue.adapters.whisper import SourceDialogueTranscriber"),
    ("clipflow.contracts.example", "from .media import CandidateSegment"),
    ("clipflow.application.example", "from clipflow.dialogue.story.timing import DialoguePlacementPolicy"),
])
def test_architecture_policy_allows_public_operations_and_composition(module, source):
    assert _architecture_violations(source, module, set()) == []


def test_shared_and_planning_contracts_do_not_load_models_or_decoders():
    code = """
import sys
from clipflow.contracts.plan import EditPlan
from clipflow.planning.models import MusicPacingPlan
from clipflow.planning.ports import DirectorRequest
from clipflow.dialogue.models import DialogueOption
from clipflow.music.models import CutGrid
assert not any(name in sys.modules for name in ('cv2','librosa','faster_whisper','demucs'))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_public_cache_entries_keep_filenames_and_survive_legacy_access(tmp_path):
    from clipflow.infrastructure.cache import VideoAnalysisCache
    from clipflow.infrastructure.cache import VideoAnalysisCache as LegacyCache

    store = VideoAnalysisCache(tmp_path)
    assert store.read_entry("speech", "example", "json") is None
    store.write_entry("speech", "example", "json", b'{"segments":[]}')
    assert (tmp_path / "cf-speech-example.json").read_bytes() == b'{"segments":[]}'
    assert LegacyCache(tmp_path).read_entry("speech", "example", "json") == b'{"segments":[]}'
    with pytest.raises(ValueError):
        store.write_entry("speech", "../escape", "json", b"bad")
    with pytest.raises(ValueError):
        store.write_entry("other", "example", "json", b"bad")
    store.clear()
    assert not (tmp_path / "cf-speech-example.json").exists()


def test_description_and_director_share_model_contract_without_feature_cycle():
    from clipflow.contracts.inference import ModelRequest, StructuredModel
    from clipflow.contracts.media import SceneCard
    from clipflow.planning.ports import DirectorModel, DirectorRequest
    from clipflow.scenes.models import SceneCard as SceneValue

    assert DirectorRequest is ModelRequest
    assert DirectorModel is StructuredModel
    assert SceneCard is SceneValue
    request = ModelRequest("prompt", {}, [SceneCard(0, b"image", "image/jpeg")], dict)
    assert request.scene_cards[0].image_bytes == b"image"


def test_features_use_canonical_imports_and_do_not_access_foreign_adapters():
    root = Path(__file__).resolve().parents[1] / "clipflow"
    sources = {path: path.read_text(encoding="utf-8") for path in root.rglob("*.py")}
    aliases = {_module_name(path, root) for path, source in sources.items() if "sys.modules[__name__]" in source}
    violations = []
    for path, source in sources.items():
        module = _module_name(path, root)
        if module in aliases:
            continue
        # __init__ imports are relative to that package, not its parent.
        if path.name == "__init__.py":
            module += ".__init__"
        violations.extend(f"{path.relative_to(root)}: {issue}" for issue in _architecture_violations(source, module, aliases))
    assert violations == []


def test_shared_cache_budget_does_not_remove_durable_assets(tmp_path):
    from clipflow.infrastructure.cache import VideoAnalysisCache

    durable = tmp_path / "voice.wav"
    catalog = tmp_path / "index.json"
    durable.write_bytes(b"saved plan audio")
    catalog.write_text("{}", encoding="utf-8")
    store = VideoAnalysisCache(tmp_path, max_bytes=8)
    store.write_entry("speech", "first", "json", b"123456")
    store.write_entry("speech", "second", "json", b"654321")
    assert store.size_bytes() <= 8
    assert store.entry_count() == 1
    store.clear()
    assert durable.read_bytes() == b"saved plan audio"
    assert catalog.read_text(encoding="utf-8") == "{}"
