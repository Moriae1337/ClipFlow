"""Executable boundaries of the feature-based modular monolith."""

import ast
import importlib
import subprocess
import sys

import pytest

from tests.helpers.paths import PROJECT_ROOT

# Lowest first: a package may import only packages listed before it, also inside functions.
LAYERS = (
    "core.contracts", "core", "source.catalog", "source.music", "source.scenes", "source.dialogue",
    "picture.rendering", "picture.segmentation", "picture.animation", "source", "picture.graphics",
    "sound", "picture.blender", "picture.effects", "picture.overlays", "picture.trials", "editing", "setup", "live",
    "agent", "sdk", "doctor", "cli",
)
# Folders that only group packages; importing anything inside them also imports these.
GROUPS = {"clipflow", "clipflow.core", "clipflow.source", "clipflow.picture"}


def _package(module):
    """Return the layer that owns a module: `clipflow.source.music.music_cues` belongs to `source.music`."""
    parts = module.split(".")[1:]
    nested = ".".join(parts[:2])
    return nested if nested in LAYERS else parts[0] if parts else ""


# Modules that drive models, decoders or FFmpeg; other features use their own feature's public modules instead.
ENGINES = tuple(f"clipflow.source.{name}" for name in (
    "dialogue.demucs", "dialogue.whisper",
    "scenes.cards", "scenes.motion_analysis", "scenes.shot_windows", "scenes.span_decoder",
))
FEATURES = {"source.dialogue", "source.music", "source.scenes", "picture.rendering"}
LEGACY_PACKAGES = {"clipflow.adapters", "clipflow.render", "clipflow.agent.planning"}
# Entry points over the interfaces; nothing else may import them (the player, setup and features stay below).
ENTRY_MODULES = {"clipflow.cli"}
INTERFACES = ("clipflow.agent.mcp", "clipflow.cli")
# A module past this many lines mixes topics; split it by topic instead of raising the limit.
MAX_MODULE_LINES = 1500


def _module_name(path, root):
    parts = path.relative_to(root).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(("clipflow", *parts))


def _architecture_violations(source, module, aliases):
    package = module.rpartition(".")[0]
    owner = _package(module)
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
            target = _package(reference)
            if owner in FEATURES and target in FEATURES and target != owner and reference.startswith(ENGINES):
                violations.append(f"{node.lineno}: foreign engine {reference}")
            if reference.startswith(INTERFACES) and owner != "agent" and module not in ENTRY_MODULES:
                violations.append(f"{node.lineno}: interface dependency {reference}")
            if owner == "core.contracts" and target != "core.contracts" and reference != "clipflow.core":
                violations.append(f"{node.lineno}: contract dependency {reference}")
            if owner == "core" and target in FEATURES:
                violations.append(f"{node.lineno}: feature dependency {reference}")
    return violations


@pytest.mark.parametrize("module,source,reason", [
    ("clipflow.source.scenes.example", "from ..dialogue import whisper", "foreign engine"),
    ("clipflow.source.scenes.example", "from clipflow.cli import main", "legacy"),
    ("clipflow.source.scenes.example", "from clipflow.render.planner import build_plan", "legacy"),
    ("clipflow.source.scenes.example", "import importlib; importlib.import_module('clipflow.cli')", "legacy"),
    ("clipflow.core.contracts.example", "from clipflow.source.scenes.models import SceneCard", "contract dependency"),
    ("clipflow.core.example", "from clipflow.source.scenes import create_scene_cards", "feature dependency"),
    ("clipflow.live.example", "from clipflow.agent.mcp import tools", "interface dependency"),
    ("clipflow.setup.example", "import clipflow.cli", "interface dependency"),
])
def test_architecture_policy_rejects_absolute_and_relative_violations(module, source, reason):
    aliases = {"clipflow.cli"}
    assert any(reason in issue for issue in _architecture_violations(source, module, aliases))


@pytest.mark.parametrize("module,source", [
    ("clipflow.source.scenes.example", "from ..music.models import CutGrid"),
    ("clipflow.source.scenes.example", "from clipflow.source.scenes import compute_visual_focus_features"),
    ("clipflow.agent.example", "from clipflow.source.dialogue.whisper import SourceDialogueTranscriber"),
    ("clipflow.core.contracts.example", "from .media import CandidateSegment"),
    ("clipflow.agent.example", "from clipflow.source.dialogue.story.timing import DialoguePlacementPolicy"),
])
def test_architecture_policy_allows_public_operations_and_composition(module, source):
    assert _architecture_violations(source, module, set()) == []


def test_features_use_canonical_imports_and_do_not_access_foreign_engines():
    root = PROJECT_ROOT / "clipflow"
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


UPWARD_IMPORTS = {
    # A graphics layer is looked up in the composition or project that places it.
    ("clipflow.picture.graphics.sources", "clipflow.picture.overlays"), ("clipflow.picture.graphics.sources", "clipflow.editing"),
    # Weight downloads report progress to the player's settings.
    ("clipflow.picture.rendering.enhance.enhancement_models", "clipflow.setup"),
}


def test_packages_import_only_lower_layers():
    root = PROJECT_ROOT / "clipflow"
    paths = {_module_name(path, root): path for path in root.rglob("*.py")}
    owners = {module.split(".")[1] for module in paths if "." in module}
    assert owners - {name.split(".")[0] for name in LAYERS} == {"moved"}
    rank = {name: index for index, name in enumerate(LAYERS)}
    upward = set()
    for module, path in paths.items():
        owner = _package(module)
        for target in _imported_modules(path, module, paths, commands=False) - GROUPS:
            package = _package(target)
            if owner in rank and package in rank and rank[package] > rank[owner]:
                upward.add((module, f"clipflow.{package}"))
    assert upward == UPWARD_IMPORTS


def test_former_module_names_reach_current_modules_and_library_code_does_not_use_them():
    from clipflow.moved import MOVED, current_name

    for old, new in MOVED.items():
        assert importlib.util.find_spec(new) is not None, new
        assert not (PROJECT_ROOT.joinpath(*old.split(".")).with_suffix(".py")).exists(), old
    from clipflow.contracts import custom_vfx as former
    from clipflow.core.contracts.effects import custom_vfx
    from clipflow.picture.rendering.raster import blurs
    from clipflow.rendering.directional import directional_blur
    assert former is custom_vfx  # A second copy would break type checks between saved and current code.
    assert directional_blur is blurs.directional_blur and blurs.__spec__.name == blurs.__name__
    root = PROJECT_ROOT / "clipflow"
    used = {name for path in root.rglob("*.py") if path.name != "moved.py"
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            for name in ([node.module] if isinstance(node, ast.ImportFrom) else
                         [item.name for item in node.names] if isinstance(node, ast.Import) else [])}
    assert {name for name in used if name and current_name(name)} == set()


def test_programs_start_by_their_former_names():
    name = "clipflow.interfaces.scene_grant"
    result = subprocess.run([sys.executable, "-m", name, "--help"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and "usage:" in result.stdout, result.stderr


def test_no_module_grows_past_the_line_limit():
    root = PROJECT_ROOT / "clipflow"
    sizes = {path.relative_to(root).as_posix(): len(path.read_text(encoding="utf-8").splitlines())
             for path in root.rglob("*.py")}
    assert {path: lines for path, lines in sizes.items() if lines > MAX_MODULE_LINES} == {}


# Everything shipped must be reachable from what users run; Blender loads two scripts by path and
# the SFX worker runs as its own process.
ENTRY_POINTS = {
    "clipflow.cli", "clipflow.agent.mcp_server", "clipflow.live.window.main", "clipflow.sdk",
    "clipflow.setup.models", "clipflow.agent.scene_grant", "clipflow.agent.live_command",
    "clipflow.agent.blender_command", "clipflow.doctor",
    "clipflow.picture.blender.scene_runtime", "clipflow.picture.blender.live_runtime", "clipflow.picture.blender.device_runtime",
    "clipflow.sound.sfx.worker",
}


def _imported_modules(path, module, modules, commands=True):
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
            names.update([base, *(f"{base}.{item.name}" for item in node.names)])
        elif commands and isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("clipflow."):
            names.add(node.value)  # import_module("clipflow...") and "-m clipflow..." commands
    found = set()
    for name in names:
        while name and name not in modules:
            name = name.rpartition(".")[0]
        parts = name.split(".")
        found.update(".".join(parts[:i]) for i in range(1, len(parts) + 1) if ".".join(parts[:i]) in modules)
    return found


def test_every_module_is_reachable_from_an_entry_point():
    root = PROJECT_ROOT / "clipflow"
    paths = {_module_name(path, root): path for path in root.rglob("*.py")}
    missing = ENTRY_POINTS - set(paths)
    assert missing == set()
    seen, stack = set(), list(ENTRY_POINTS)
    while stack:
        module = stack.pop()
        if module not in seen:
            seen.add(module)
            stack.extend(_imported_modules(paths[module], module, paths))
    assert sorted(set(paths) - seen) == []
