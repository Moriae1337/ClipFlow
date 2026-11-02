"""Video editing pipeline, sequence timing, and retrieval."""

from importlib import import_module

_EXPORTS = {
    "catalog_edit": "clipflow.application.editing.edit",
    "create_edit": "clipflow.application.editing.edit",
    "assemble_outline": "clipflow.application.editing.planning",
    "outline_source": "clipflow.application.editing.planning",
    "retrieve_outline": "clipflow.application.editing.retrieval",
    "time_sequence": "clipflow.application.editing.timing",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORTS[name])
    target = "catalog_edit" if name == "create_edit" else name
    value = getattr(module, target)
    globals()[name] = value
    return value
