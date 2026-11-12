"""Inventory a folder and drain a recoverable, parallel window scene-indexing queue."""

from pathlib import Path


def library_status(catalog_path: Path):
    """Read current-content/recipe progress without taking the worker lock or creating a database."""
    if not Path(catalog_path).is_file():
        raise ValueError("Catalog must exist; run import-videos or index-library first")
    from clipflow.application.sources.windowed_indexing import window_status

    return window_status(catalog_path)


def index_library(folder: Path, catalog_path: Path, *, retry_failed=False, progress=None, workers=8, window_seconds=None, decoder_threads=0):
    """Index every video through durable windows; interrupted windows resume, completed ones are reused.

    No AI calls. Windows from different videos are interleaved across ``workers``.
    """
    from clipflow.application.sources.windowed_indexing import index_windows

    return index_windows(folder, catalog_path, window_seconds=60 if window_seconds is None else window_seconds,
                         workers=workers, retry_failed=retry_failed, progress=progress, decoder_threads=decoder_threads)
