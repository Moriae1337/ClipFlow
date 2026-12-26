"""Check indexing of the media library and its inspection cache."""

import sys

import pytest


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Python 3.10 serializes a running function differently each time")
def test_catalog_stages_reuse_one_inspection_of_the_same_scenes(tmp_path):
    # 33c6c1bb: capacity, verified capacity, assembly and timing inspected the same scenes again.
    from clipflow.core.contracts.media import CandidateSegment
    from clipflow.editing.review.inspection_cache import cached_safe_spans

    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    shots = [CandidateSegment(asset_id="s", file_path=str(source), source_start=a, source_end=a + 2.0)
             for a in (0.0, 4.0)]
    calls = []

    def inspect(ids, candidates, scene_workers):
        calls.append(list(ids))
        return {str(i): [(candidates[i].source_start, candidates[i].source_end)] for i in ids}

    first = cached_safe_spans(shots, "src", tmp_path, scene_workers=2, inspect=inspect)
    again = cached_safe_spans(shots[::-1], "src", tmp_path, scene_workers=2, inspect=inspect)
    assert calls == [[0, 1]]
    assert again == {"0": first["1"], "1": first["0"]}
