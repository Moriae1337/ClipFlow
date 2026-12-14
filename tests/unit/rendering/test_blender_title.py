"""Check editable Blender title parameters."""

import pytest
from pydantic import ValidationError

from clipflow.rendering.blender_title import BlenderTitleParameters


def test_title_round_trip():
    title = BlenderTitleParameters(text="IMPACT")

    restored = BlenderTitleParameters.model_validate_json(
        title.model_dump_json()
    )

    assert restored == title
    assert restored.particle_count == 1500
    assert restored.seed == 42


def test_title_revision_preserves_other_parameters():
    original = BlenderTitleParameters(text="IMPACT")

    revised = BlenderTitleParameters.model_validate({
        **original.model_dump(),
        "text": "LEGEND",
        "color": "#C0C0C0",
        "particle_count": 750,
    })

    assert original.text == "IMPACT"
    assert revised.text == "LEGEND"
    assert revised.color == "#C0C0C0"
    assert revised.particle_count == 750
    assert revised.seed == original.seed
    assert revised.extrusion == original.extrusion
    assert revised.bevel == original.bevel


@pytest.mark.parametrize(
    "change",
    [
        {"text": "   "},
        {"extrusion": -1},
        {"bevel": -1},
        {"color": "gold"},
        {"particle_count": -1},
        {"particle_count": True},
        {"seed": -1},
        {"unknown": 1},
    ],
)
def test_invalid_title_parameters(change):
    with pytest.raises(ValidationError):
        BlenderTitleParameters.model_validate({
            "text": "IMPACT",
            **change,
        })
