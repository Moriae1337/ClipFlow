"""Catalog implementation has canonical subdomain owners and no flat redirects."""

from pathlib import Path


def test_catalog_operations_have_canonical_owners():
    from clipflow.catalog import SourceCatalog, cache, fingerprint_source, reviews
    from clipflow.catalog.adapters.local_encoder import LocalTextEncoder
    from clipflow.catalog.descriptions.jobs import prepare_additional_job
    from clipflow.catalog.retrieval.lexical import search_descriptions
    from clipflow.catalog.retrieval.semantic import hybrid_search

    assert SourceCatalog.__module__ == "clipflow.catalog.storage.store"
    assert fingerprint_source is cache.fingerprint_source
    assert LocalTextEncoder.__module__ == "clipflow.catalog.adapters.local_encoder"
    assert prepare_additional_job.__module__ == "clipflow.catalog.descriptions.jobs"
    assert search_descriptions.__module__ == "clipflow.catalog.retrieval.lexical"
    assert hybrid_search.__module__ == "clipflow.catalog.retrieval.semantic"
    assert reviews.export_description_review.__module__ == "clipflow.catalog.reviews"


def test_catalog_old_flat_implementations_are_removed():
    import clipflow.catalog

    root = Path(clipflow.catalog.__file__).parent
    for name in (
        "assets",
        "review",
        "store",
        "schema",
        "migrations",
        "search",
        "semantic",
        "local_encoder",
        "description_jobs",
    ):
        assert not (root / (name + ".py")).exists(), name


def test_encoder_settings_have_one_owner():
    import ast

    from clipflow.catalog import settings
    from clipflow.catalog.adapters import local_encoder

    assert local_encoder.MODEL == settings.MODEL
    assert local_encoder.REVISION == settings.REVISION
    tree = ast.parse(Path(local_encoder.__file__).read_text(encoding="utf-8"))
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
    snippets = [(root / "docs/evaluations/evaluate_nanami_full_queries.py").read_text(encoding="utf-8")]
    for relative in ("scripts/build-worker.ps1", "docs/catalog-edit.md"):
        text = (root / relative).read_text(encoding="utf-8")
        snippets.extend(re.findall(r'python -c "([^"\n]+)"', text))
    for source in snippets:
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("clipflow.catalog")
            ):
                assert importlib.util.find_spec(node.module) is not None, node.module
