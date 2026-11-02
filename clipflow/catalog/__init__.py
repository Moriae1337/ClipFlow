"""Durable source analysis, independent of disposable caches and edit plans."""

from importlib import import_module

_EXPORTS = {
    "SourceCatalog": "clipflow.catalog.store",
    "fingerprint_source": "clipflow.catalog.cache",
    "LocalTextEncoder": "clipflow.catalog.encoder",
    "search_descriptions": "clipflow.catalog.search",
    "semantic_search": "clipflow.catalog.search",
    "hybrid_search": "clipflow.catalog.search",
    "prepare_additional_job": "clipflow.catalog.description_jobs",
    "export_description_review": "clipflow.catalog.reviews",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
