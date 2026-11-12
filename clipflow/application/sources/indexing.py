"""Import reusable source evidence without music, model calls or edit planning."""

from dataclasses import asdict
from pathlib import Path

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.application.sources.inventory import _probe_video
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.adapters.windows import analyze_source_any_rate, window_version


def index_source(video_path: Path, catalog_path: Path, *, expected_digest=None, workers=8):
    """Persist one source, reusing any complete catalog analysis of the same content.

    New sources are cut by parallel constant-frame-rate windows; variable-frame-rate sources are
    cut from a cached CFR proxy next to the catalog, keeping original identity and seconds.

    :param workers: Concurrent decode windows for a new analysis (1–16).
    :raises ValueError: Changed or variable-frame-rate source, incomplete evidence or unsafe destination.
    """
    source = Path(video_path).resolve()
    if source == Path(catalog_path).resolve():
        raise ValueError("Catalog destination must differ from the source video")
    digest = fingerprint_source(source)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Source changed since indexing was queued; import it again")
    with SourceCatalog(catalog_path) as catalog:
        # Legacy and windowed analyses are both reusable; library upgrades must not re-cut a source.
        existing = catalog.get_source_analysis(digest, SOURCE_ANALYSIS_VERSION)
        profiles = None
        if existing:
            candidates = [
                CandidateSegment.model_validate({**shot["candidate"], "file_path": str(source)})
                for shot in existing["shots"]
            ]
            version, origin = existing["analysis_version"], "catalog"
        else:
            proxies = Path(catalog_path).resolve().parent / "proxies"
            measured = analyze_source_any_rate(source, digest, _probe_video(source), proxies, workers=workers)
            if fingerprint_source(source) != digest:
                raise ValueError("Source changed during analysis")
            if not measured.complete or len(measured.motion_profiles) != len(measured.candidates):
                raise ValueError("Incomplete source motion evidence or scene detection")
            candidates = measured.candidates
            profiles = [asdict(profile) for profile in measured.motion_profiles]
            version, origin = window_version(), "analysis"
        snapshot = catalog.import_source(
            source,
            candidates,
            analysis_version=version,
            motion_profiles=profiles,
            expected_digest=digest,
        )
    return {**snapshot, "indexing_origin": origin}
