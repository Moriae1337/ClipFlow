"""Executable boundaries of the feature-based modular monolith."""

import ast
import importlib
import symtable

import pytest

from tests.helpers.paths import PACKAGE

# Lowest first: a package may import only packages listed before it, also inside functions.
LAYERS = (
    "core.contracts", "core",
    "picture.rendering", "picture.segmentation", "picture.animation", "picture.graphics",
    "sound", "picture.blender", "picture.effects", "picture.overlays", "picture.trials", "editing", "setup", "live",
    "agent", "sdk", "cli",
)
# Folders that only group packages; importing anything inside them also imports these.
GROUPS = {"clipflow", "clipflow.core", "clipflow.picture"}


def _package(module):
    """Return the layer that owns a module: `clipflow.sound.whisper` belongs to `sound`."""
    parts = module.split(".")[1:]
    nested = ".".join(parts[:2])
    return nested if nested in LAYERS else parts[0] if parts else ""


# Modules that drive models, decoders or FFmpeg; other features use their own feature's public modules instead.
ENGINES = ("clipflow.sound.demucs", "clipflow.sound.whisper")
FEATURES = {"sound", "picture.rendering"}
LEGACY_PACKAGES = {"clipflow.source", "clipflow.adapters", "clipflow.render", "clipflow.agent.planning"}
# Entry points over the interfaces; nothing else may import them (the player, setup and features stay below).
ENTRY_MODULES = {"clipflow.cli"}
INTERFACES = ("clipflow.agent.mcp", "clipflow.cli")
# A module past this many lines mixes topics; split it by topic instead of raising the limit.
MAX_MODULE_LINES = 1500


class Module:
    """Collect import evidence once, discarding the syntax tree after each file."""

    def __init__(self, name, source, *, package=False):
        self.lines = len(source.splitlines())
        self.alias = "sys.modules[__name__]" in source
        self.references = []
        self.imports = []
        self.names = symtable.symtable(source, name, "exec").get_identifiers() if package else None
        self.commands = set()
        parent = name if package else name.rpartition(".")[0]
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                for item in node.names:
                    self.imports.append((node.lineno, item.name))
                    self.references.append((node.lineno, item.name))
            elif isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name("." * node.level + (node.module or ""), parent)
                self.imports.append((node.lineno, base))
                self.references.append((node.lineno, base))
                self.references.extend((node.lineno, f"{base}.{item.name}") for item in node.names)
            elif isinstance(node, ast.Call) and node.args and (
                isinstance(node.func, ast.Name) and node.func.id == "import_module"
                or isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "importlib" and node.func.attr == "import_module"
            ):
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    self.imports.append((node.lineno, arg.value))
                    self.references.append((node.lineno, arg.value))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("clipflow."):
                self.commands.add(node.value)

    def dependencies(self, modules, *, commands=False):
        """Include imported parent packages and optionally names launched with `-m`."""
        names = {name for _, name in self.references}
        if commands:
            names.update(self.commands)
        for name in names:
            while name:
                if name in modules:
                    yield name
                name = name.rpartition(".")[0]


@pytest.fixture(scope="module")
def modules():
    result = {}
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        package = parts[-1] == "__init__"
        name = ".".join(("clipflow", *(parts[:-1] if package else parts)))
        result[name] = Module(name, path.read_text(encoding="utf-8"), package=package)
    return result


def _architecture_violations(info, module):
    owner = _package(module)
    violations = []
    for line, reference in info.references:
        if any(reference == alias or reference.startswith(alias + ".") for alias in LEGACY_PACKAGES):
            violations.append(f"{line}: legacy {reference}")
        parts = reference.split(".")
        if len(parts) < 2 or parts[0] != "clipflow":
            continue
        target = _package(reference)
        if owner in FEATURES and target in FEATURES and target != owner and reference.startswith(ENGINES):
            violations.append(f"{line}: foreign engine {reference}")
        if reference.startswith(INTERFACES) and owner != "agent" and module not in ENTRY_MODULES:
            violations.append(f"{line}: interface dependency {reference}")
        if owner == "core.contracts" and target != "core.contracts" and reference != "clipflow.core":
            violations.append(f"{line}: contract dependency {reference}")
        if owner == "core" and target in FEATURES:
            violations.append(f"{line}: feature dependency {reference}")
    return violations


@pytest.mark.parametrize("module,source,reason", [
    ("clipflow.picture.rendering.example", "from ...sound import whisper", "foreign engine"),
    ("clipflow.sound.example", "from clipflow.cli import main", "interface dependency"),
    ("clipflow.sound.example", "from clipflow.render.planner import build_plan", "legacy"),
    ("clipflow.sound.example", "import importlib; importlib.import_module('clipflow.cli')", "interface dependency"),
    ("clipflow.core.contracts.example", "from clipflow.sound.whisper import FasterWhisperEngine", "contract dependency"),
    ("clipflow.core.example", "from clipflow.sound.transcripts import open_transcripts", "feature dependency"),
    ("clipflow.live.example", "from clipflow.agent.mcp import tools", "interface dependency"),
    ("clipflow.setup.example", "import clipflow.cli", "interface dependency"),
])
def test_architecture_policy_rejects_absolute_and_relative_violations(module, source, reason):
    assert any(reason in issue for issue in _architecture_violations(Module(module, source), module))


@pytest.mark.parametrize("module,source", [
    ("clipflow.sound.example", "from ..core.files import fingerprint_source"),
    ("clipflow.sound.example", "from clipflow.sound.transcripts import open_transcripts"),
    ("clipflow.agent.example", "from clipflow.sound.whisper import FasterWhisperEngine"),
    ("clipflow.core.contracts.example", "from .project import ProjectPlan"),
    ("clipflow.agent.example", "from clipflow.editing.dialogue.dialogue_timing import spoken_spans"),
])
def test_architecture_policy_allows_public_operations_and_composition(module, source):
    assert _architecture_violations(Module(module, source), module) == []


def test_features_use_canonical_imports_and_do_not_access_foreign_engines(modules):
    assert not {name for name, info in modules.items() if info.alias}
    violations = [f"{name}: {issue}" for name, info in modules.items()
                  for issue in _architecture_violations(info, name)]
    assert violations == []


def test_internal_imports_resolve_to_existing_modules(modules):
    missing = []
    for name, info in modules.items():
        for line, target in info.imports:
            if target.startswith("clipflow.") and target not in modules:
                missing.append(f"{name}:{line} imports missing {target}")
        for line, target in info.references:
            base, _, member = target.rpartition(".")
            parent = modules.get(base)
            if parent and parent.names is not None and target not in modules and member not in parent.names:
                missing.append(f"{name}:{line} imports missing {target}")
    assert not missing, "\n".join(sorted(set(missing)))


def test_packages_import_only_lower_layers(modules):
    owners = {module.split(".")[1] for module in modules if "." in module}
    assert owners <= {name.split(".")[0] for name in LAYERS}
    rank = {name: index for index, name in enumerate(LAYERS)}
    upward = set()
    for module, info in modules.items():
        owner = _package(module)
        for target in set(info.dependencies(modules)) - GROUPS:
            package = _package(target)
            if owner in rank and package in rank and rank[package] > rank[owner]:
                upward.add((module, f"clipflow.{package}"))
    assert not upward


def test_no_module_grows_past_the_line_limit(modules):
    assert {name: info.lines for name, info in modules.items() if info.lines > MAX_MODULE_LINES} == {}


# Everything shipped must be reachable from what users run; Blender loads its scripts by path and
# the SFX worker runs as its own process.
ENTRY_POINTS = {
    "clipflow.cli", "clipflow.agent.mcp_server", "clipflow.live.window.main", "clipflow.sdk",
    "clipflow.setup.models", "clipflow.agent.scene_grant", "clipflow.agent.live_command",
    "clipflow.agent.blender_command",
    "clipflow.picture.blender.device_runtime", "clipflow.picture.blender.kept_runtime",
    "clipflow.sound.sfx.worker",
}


def test_every_module_is_reachable_from_an_entry_point(modules):
    assert ENTRY_POINTS <= modules.keys()
    seen, stack = set(), list(ENTRY_POINTS)
    while stack:
        module = stack.pop()
        if module not in seen:
            seen.add(module)
            stack.extend(modules[module].dependencies(modules, commands=True))
    assert sorted(modules.keys() - seen) == []
