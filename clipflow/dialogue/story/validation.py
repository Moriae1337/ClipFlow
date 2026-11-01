"""Validate declared listener context against selected evidence."""

from typing import Sequence

from clipflow.dialogue.models import DialogueClarityAudit


def validate_dialogue_clarity(
    audit: DialogueClarityAudit, cue_ids: list[str], unit_ids: Sequence[str]
) -> None:
    """Require complete audit coverage and references to actually selected evidence.

    This verifies declared evidence links, not the truth of the model's interpretation.
    """
    if [beat.cue_id for beat in audit.beats] != cue_ids:
        raise ValueError("Voice clarity must explain every selected cue in playback order")
    selected = set(cue_ids)
    for beat in audit.beats:
        if beat.unresolved_context:
            raise ValueError(
                f"Unresolved voice context for {beat.cue_id}: " + "; ".join(beat.unresolved_context)
            )
        if not beat.context_cue_ids and not beat.context_unit_ids:
            raise ValueError(f"Voice context for {beat.cue_id} needs selected evidence")
        if not set(beat.context_cue_ids) <= selected or not set(beat.context_unit_ids) <= set(unit_ids):
            raise ValueError(f"Voice context for {beat.cue_id} references unselected evidence")
