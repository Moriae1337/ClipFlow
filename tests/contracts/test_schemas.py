import pytest
from pydantic import ValidationError

from clipflow.core.contracts.plan import TimelineClip


def test_timeline_clip_matching_duration():
    fields = dict(asset_path="/videos/raw_01.mp4", source_start=2.0, timeline_start=0.0, timeline_end=2.0)
    assert TimelineClip(**fields, source_end=4.0).clip_duration == 2.0
    with pytest.raises(ValidationError):
        TimelineClip(**fields, source_end=5.0)
