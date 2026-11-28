"""Split a transcript into conversations at pauses that are long for that transcript."""

from clipflow.contracts.speech import SpeechAnalysis

# The longest fifth of pauses opens a conversation; the threshold adapts to each video
# (live transcripts: 1.2 s for mira, 2.6 s for kade), but a pause under 1 s never does.
LONG_PAUSE_QUANTILE = 0.8
MIN_CONVERSATION_PAUSE_SECONDS = 1.0


def conversation_starts(analysis: SpeechAnalysis, hidden: set[int]) -> list[int]:
    """Return indexes of visible segments that open a conversation, in order.

    :param hidden: Segment indexes the model does not read; their pauses are skipped over.
    """
    visible = [(i, s) for i, s in enumerate(analysis.segments) if i not in hidden]
    if not visible:
        return []
    gaps = [b.start - a.end for (_, a), (_, b) in zip(visible, visible[1:])]
    ordered = sorted(gaps)
    threshold = max(
        MIN_CONVERSATION_PAUSE_SECONDS,
        ordered[int(LONG_PAUSE_QUANTILE * (len(ordered) - 1))] if ordered else 0.0,
    )
    return [visible[0][0]] + [i for (i, _), gap in zip(visible[1:], gaps) if gap >= threshold]
