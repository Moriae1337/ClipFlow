"""Inventory a folder and drain a recoverable, single-worker scene-indexing queue."""

from pathlib import Path

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.application.sources.indexing import index_source
from clipflow.application.sources.inventory import import_videos
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import catalog_lock
from clipflow.catalog.index_queue import IndexQueue


def library_status(catalog_path: Path, *, windowed=False):
    """Read current-content/recipe progress without taking the worker lock or creating a database."""
    if not Path(catalog_path).is_file():
        raise ValueError("Catalog must exist; run import-videos or index-library first")
    if windowed:
        from clipflow.application.sources.windowed_indexing import window_status

        return window_status(catalog_path)
    with SourceCatalog(catalog_path) as catalog:
        return IndexQueue(catalog.connection, SOURCE_ANALYSIS_VERSION).report()


def index_library(folder: Path, catalog_path: Path, *, retry_failed=False, progress=None, workers=1, window_seconds=None, decoder_threads=0):
    """Commit one video at a time; interrupted videos restart, completed analyses are reused.

    No AI calls. The lock prevents a second worker from reclaiming active work.
    A kill after analysis publication is safe: index_source verifies and reuses it.
    """
    from clipflow.application.sources.windowed_indexing import index_windows, validate_limits

    seconds = 60 if window_seconds is None else window_seconds
    validate_limits(workers, seconds, decoder_threads)
    if window_seconds is not None or workers != 1 or decoder_threads != 0:
        return index_windows(folder, catalog_path, window_seconds=seconds, workers=workers,
                             retry_failed=retry_failed, progress=progress, decoder_threads=decoder_threads)
    catalog_path = Path(catalog_path).resolve()
    with catalog_lock(catalog_path, "indexing"):
        inventory = import_videos(folder, catalog_path)
        with SourceCatalog(catalog_path) as catalog:
            queue = IndexQueue(catalog.connection, SOURCE_ANALYSIS_VERSION)
            queue.enqueue(inventory["files"])
            queue.recover(retry_failed)
            while (job := queue.claim()) is not None:
                if progress:
                    progress(job)
                try:
                    result = index_source(Path(job["path"]), catalog_path, measure_motion=True,
                                          expected_digest=job["source_id"])
                except Exception as error:
                    queue.finish(job, error=str(error) or type(error).__name__)
                    status = "failed"
                else:
                    queue.finish(job, result=result)
                    status = "succeeded"
                if progress:
                    progress({**job, "status": status})
            return {"inventory": inventory, "queue": queue.report()}
