"""Translate a finished edit plan into a preview; no editorial selection."""


def __getattr__(name):
    if name != "render_preview":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from clipflow.rendering.renderer import render_preview

    return render_preview


__all__ = ["render_preview"]
