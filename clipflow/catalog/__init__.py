"""Durable source analysis, independent of disposable caches and edit plans."""

from importlib import import_module

_EXPORTS = {
    "SourceCatalog": "clipflow.catalog.storage.store",
    "fingerprint_source": "clipflow.catalog.cache",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
