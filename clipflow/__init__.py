"""ClipFlow — Video editing tools for agents."""

from importlib import import_module
from typing import Any

__version__ = "0.0.1"

_EXPORTS = {
    "generate_edit": "clipflow.application.generate",
    "catalog_edit": "clipflow.application.editing.edit",
    "EditPlan": "clipflow.contracts.plan",
    "CandidateSegment": "clipflow.contracts.media",
}

__all__ = ["__version__", *list(_EXPORTS)]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
