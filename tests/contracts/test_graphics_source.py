"""Check graphics revision metadata independently of local media."""

import pytest
from pydantic import ValidationError

from clipflow.contracts.graphics_source import GraphicsSource


@pytest.fixture
def source():
    return GraphicsSource(
        id="impact_title",
        revision=1,
        engine="hyperframes",
        engine_version="0.10.41",
        entrypoint="scene/index.html",
        assets=("scene/animation.js", "scene/assets/logo.png"),
        parameters={"text": "IMPACT", "glitch": {"enabled": True, "strengths": [0.25, 0.5]}},
        width=1920,
        height=1080,
        fps_num=30000,
        fps_den=1001,
        duration_frames=1,
        alpha_mode="straight",
        output_sha256="0123456789abcdef" * 4,
    )


def test_graphics_source_round_trip(source):
    payload = source.model_dump_json()
    restored = GraphicsSource.model_validate_json(payload)

    assert restored == source
    assert restored.parameters["text"] == "IMPACT"
    assert restored.parameters["glitch"] == {"enabled": True, "strengths": [0.25, 0.5]}
    assert (restored.fps_num, restored.fps_den) == (30000, 1001)
    assert restored.duration_frames == 1


@pytest.mark.parametrize(
    "change",
    [
        {"fps_num": 0},
        {"fps_den": 0},
        {"duration_frames": -1},
        {"duration_frames": True},
        {"output_sha256": "a" * 63},
        {"output_sha256": "g" * 64},
        {"version": "clipflow.graphics/2"},
        {"unknown": "value"},
    ],
)
def test_invalid_graphics_source(source, change):
    with pytest.raises(ValidationError) as exc:
        GraphicsSource.model_validate({**source.model_dump(), **change})
    assert exc.value.errors()[0]["loc"] == tuple(change)
