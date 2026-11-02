"""Catalog implementation has canonical flat owners within feature boundaries."""

from pathlib import Path


def test_catalog_operations_have_canonical_owners():
    from clipflow.catalog import SourceCatalog, cache, fingerprint_source, reviews
    from clipflow.catalog.description_jobs import prepare_additional_job
    from clipflow.catalog.encoder import LocalTextEncoder
    from clipflow.catalog.search import hybrid_search, search_descriptions

    assert SourceCatalog.__module__ == "clipflow.catalog.store"
    assert fingerprint_source is cache.fingerprint_source
    assert LocalTextEncoder.__module__ == "clipflow.catalog.encoder"
    assert prepare_additional_job.__module__ == "clipflow.catalog.description_jobs"
    assert search_descriptions.__module__ == "clipflow.catalog.search"
    assert hybrid_search.__module__ == "clipflow.catalog.search"
    assert reviews.export_description_review.__module__ == "clipflow.catalog.reviews"


def test_catalog_subpackages_are_flattened():
    import clipflow.catalog

    root = Path(clipflow.catalog.__file__).parent
    for name in ("storage", "adapters", "descriptions", "retrieval"):
        assert not (root / name).exists(), f"Subpackage {name} should be flattened"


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

    root = Path(__file__).parents[1]
    snippets = []
    for relative in (
        "docs/evaluations/evaluate_nanami_full_queries.py",
        "scripts/build-worker.ps1",
        "docs/catalog-edit.md",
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
