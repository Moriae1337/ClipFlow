"""Check concurrent review ordering and evidence boundaries."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from clipflow.application.editing.iteration import Sync
from clipflow.interfaces.mcp.render_review import RenderReview
from clipflow.interfaces.mcp.tools import with_sheets

pytest.importorskip("mcp")


def test_sheet_metadata_preserves_text_and_numbers():
    payload = {"caption": "a, b: c", "sampled_times": [1.25, 2.0], "labels": [None, True]}
    text = with_sheets(dict(payload, sheets=[]), "test")[0].text
    assert json.loads(text) == payload
    assert len(text) < len(json.dumps(payload, indent=0))


@pytest.mark.parametrize("fail", [True, False])
def test_sync_keeps_frame_priority_when_audio_finishes_first(monkeypatch, fail):
    review = RenderReview(None)
    pending = []
    ready = asyncio.Event()

    async def sample(jobs, actions, action, options, *, pending):
        if action == "listen":
            ready.set()
        else:
            await asyncio.wait_for(ready.wait(), timeout=2)
        pending.append(action)
        if fail:
            raise ValueError(action)
        return [SimpleNamespace(type="image" if action == "frames" else "audio")]

    monkeypatch.setattr(review, "sample", sample)
    request = Sync(video="test.mp4", start=0, end=1, frames=4)
    operation = review._window(None, None, request, pending)
    if fail:
        with pytest.raises(ValueError, match="^frames$"):
            asyncio.run(operation)
        assert pending == []
    else:
        assert [part.type for part in asyncio.run(operation)] == ["text", "image", "audio"]
        assert pending == ["frames", "listen"]
