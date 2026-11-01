"""Real transcript excerpts and proposed dialogue evaluation cases."""

# Original segment indexes and source times are preserved.
NANAMI_SEGMENTS = (
    (
        3,
        5.76,
        8.40,
        "Accumulation of those little moments of despair in life",
    ),
    (4, 8.40, 10.86, "is what makes a person an adult."),
    (19, 57.13, 58.45, "I've no regrets."),
)

NANAMI_CASES = (
    {
        "id": "complete_thought",
        "query": "Find a complete thought about becoming an adult.",
        "required_segment_indexes": (3, 4),
        "voice_budget_seconds": 8.0,
        "expected_outcome": "accept",
        "reason": "Both segments are needed to complete the thought.",
    },
    {
        "id": "thought_exceeds_budget",
        "query": "Find a complete thought about becoming an adult.",
        "required_segment_indexes": (3, 4),
        "voice_budget_seconds": 5.0,
        "expected_outcome": "reject",
        "reason": "The excerpt lasts 5.10 seconds before padding.",
    },
    {
        "id": "single_quote",
        "query": "Find a short statement about having no regrets.",
        "required_segment_indexes": (19,),
        "voice_budget_seconds": 3.0,
        "expected_outcome": "accept",
        "reason": "A single quote is allowed; a conversation is optional.",
    },
)

TOJI_SEGMENTS = (
    (7, 26.18, 27.48, "Oh, that maid."),
    (8, 28.34, 29.60, "She's probably dead."),
    (20, 101.66, 104.24, "I didn't cut you badly enough to kill you."),
)

TOJI_CASES = (
    {
        "id": "pronoun_requires_context",
        "query": "Find a statement about the maid's possible death.",
        "required_segment_indexes": (8,),
        "required_context_indexes": (7,),
        "expected_context_status": "requires_context",
        "reason": "She's does not identify the person on its own.",
    },
    {
        "id": "preserve_negation",
        "query": "Find a statement that the wound was not fatal.",
        "required_segment_indexes": (20,),
        "required_context_indexes": (),
        "expected_context_status": "standalone",
        "reason": "Removing didn't would change the meaning.",
    },
)
