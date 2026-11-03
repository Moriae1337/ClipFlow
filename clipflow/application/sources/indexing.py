"""Import reusable source evidence without music, model calls or edit planning."""

from dataclasses import asdict
from pathlib import Path

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.media import CandidateSegment
from clipflow.scenes import extract_source_analysis


def index_source(video_path: Path, catalog_path: Path, *, measure_motion=False, expected_digest=None):
    """Persist one source, reusing only content-verified catalog evidence.

    :raises ValueError: Changed source, incomplete new evidence or unsafe destination.
    """
    source = Path(video_path).resolve()
    if source == Path(catalog_path).resolve():
        raise ValueError("Catalog destination must differ from the source video")
    digest = fingerprint_source(source)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Source changed since indexing was queued; import it again")
    with SourceCatalog(catalog_path) as catalog:
        existing = catalog.get_source_analysis(digest, SOURCE_ANALYSIS_VERSION)
        profiles = None
        if existing and (
            not measure_motion or all(s["motion_profile"] is not None for s in existing["shots"])
        ):
            candidates = [
                CandidateSegment.model_validate({**shot["candidate"], "file_path": str(source)})
                for shot in existing["shots"]
            ]
            origin = "catalog"
        else:
            measured = extract_source_analysis(str(source), asset_id="catalog")
            if fingerprint_source(source) != digest:
                raise ValueError("Source changed during analysis")
            if not measured.complete or len(measured.motion_profiles) != len(measured.candidates):
                raise ValueError("Incomplete source motion evidence or scene detection")
            candidates = measured.candidates
            profiles = [asdict(profile) for profile in measured.motion_profiles]
            origin = "analysis"
        snapshot = catalog.import_source(
            source,
            candidates,
            analysis_version=existing["analysis_version"] if origin == "catalog" else SOURCE_ANALYSIS_VERSION,
            motion_profiles=profiles,
            expected_digest=digest,
        )
    return {**snapshot, "indexing_origin": origin}
