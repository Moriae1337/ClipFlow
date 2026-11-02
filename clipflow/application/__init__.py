"""Application use cases coordinating ClipFlow domain services."""

from importlib import import_module

_EXPORTS = {
    "generate_edit": "clipflow.application.generate",
    "catalog_edit": "clipflow.application.editing.edit",
    "create_edit": "clipflow.application.editing.edit",
    "index_source": "clipflow.application.sources.indexing",
    "describe_source": "clipflow.application.sources.descriptions",
    "search_source": "clipflow.application.sources.search",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name])
        target = "catalog_edit" if name == "create_edit" else name
        value = getattr(module, target)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
