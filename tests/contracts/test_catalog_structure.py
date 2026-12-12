"""Catalog encoder settings and documented imports."""

from pathlib import Path

from tests.helpers.paths import PROJECT_ROOT


def test_encoder_settings_have_one_owner():
    import ast

    from clipflow.catalog import encoder, settings

    assert encoder.MODEL == settings.MODEL
    assert encoder.REVISION == settings.REVISION
    tree = ast.parse(Path(encoder.__file__).read_text(encoding="utf-8"))
    assert not any(
        isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id in ("MODEL", "REVISION") for target in node.targets
        )
        for node in tree.body
    )


def test_packaging_and_documented_scripts_resolve_catalog_imports():
    import ast
    import importlib.util
    import re

    root = PROJECT_ROOT
    snippets = []
    for relative in (
        "scripts/build-worker.ps1",
        "README.md",
    ):
        target = root / relative
        if target.exists():
            text = target.read_text(encoding="utf-8")
            if target.suffix == ".py":
                snippets.append(text)
            else:
                snippets.extend(re.findall(r'python -c "([^"\n]+)"', text))
    for source in snippets:
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("clipflow.catalog")
            ):
                assert importlib.util.find_spec(node.module) is not None, node.module
