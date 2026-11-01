"""Select requested dialogue before invoking a replaceable separator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

from clipflow.dialogue.models import DialogueOption, IsolatedDialogue
from clipflow.dialogue.ports import DialogueSeparator
from clipflow.tracing import annotate_trace, traced

logger = logging.getLogger(__name__)


@traced("audio.isolate_selected_dialogue")
def isolate_selected_dialogue(
    options: List[DialogueOption],
    selected_cue_ids: List[str],
    output_dir: Path,
    *,
    separator: DialogueSeparator,
) -> Dict[str, IsolatedDialogue]:
    """Separate matching selected cues in their supplied option order.

    :returns: Cue-keyed stems; unmatched IDs and separator omissions are absent.
    Separator failures propagate to the caller.
    """
    selected_ids = set(selected_cue_ids)
    selected = [option for option in options if option.cue_id in selected_ids]
    annotate_trace(requested_phrases=len(selected_ids), matched_phrases=len(selected), isolated_phrases=0)
    if not selected:
        logger.debug("Voice isolation skipped: %d requested phrases, no matching excerpts", len(selected_ids))
        return {}

    results = separator.isolate(selected, output_dir)
    annotate_trace(isolated_phrases=len(results), failed_phrases=len(selected) - len(results))
    logger.info("Voice isolation: %d/%d selected phrases ready", len(results), len(selected))
    return results
