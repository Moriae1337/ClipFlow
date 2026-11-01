"""Planning ownership preserves model, prompt and execution contracts."""

import inspect
import json
import subprocess
import sys
from pathlib import Path

from clipflow.planning import chapter_assembly, models, music_pacing, sequence_timing


def test_planning_models_and_prompt_have_canonical_owners():
    from clipflow.planning import prompts

    for name in ("MusicPacingPart", "MusicPacingPlan"):
        assert getattr(models, name).__module__ == models.__name__
    assert music_pacing.MusicPacingPlan is models.MusicPacingPlan
    assert music_pacing.PACING_PROMPT == prompts.PACING_PROMPT


def test_original_planning_schemas_prompt_and_signatures_are_unchanged():
    from clipflow.planning.prompts import PACING_PROMPT

    expected = json.loads(
        (Path(__file__).parent / "fixtures" / "planning_refactor_contract.json").read_text(encoding="utf-8")
    )
    operations = (
        music_pacing.plan_music_pacing,
        chapter_assembly.allocate_chapter_durations,
        chapter_assembly.prepare_assembly_proposals,
        sequence_timing.time_ordered_sequence,
    )
    assert {
        "schemas": {name: getattr(models, name).model_json_schema() for name in expected["schemas"]},
        "prompt": PACING_PROMPT,
        "signatures": {operation.__name__: str(inspect.signature(operation)) for operation in operations},
    } == expected


def test_planning_values_and_public_facade_do_not_load_adapters():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.planning import plan_music_pacing, prepare_assembly_proposals, time_ordered_sequence
from clipflow.planning.models import MusicPacingPlan
from clipflow.planning.prompts import PACING_PROMPT
assert not any(name in sys.modules for name in ('cv2', 'librosa', 'google.genai'))
assert not any(name.startswith('clipflow.planning.adapters') for name in sys.modules)
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
