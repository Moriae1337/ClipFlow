"""Vision-language model integration for candidate descriptions and query verification."""

from clipflow.scenes.vlm.descriptions import (
    DESCRIPTION_PROMPT,
    DescriptionCache,
    SceneDescriber,
    parse_description_batch,
    prepare_description_batch,
    source_description_recipe,
    validate_description_workers,
)
from clipflow.scenes.vlm.verification import (
    SEARCH_VERIFICATION_PROMPT,
    parse_search_verification,
    prepare_search_verification,
)

__all__ = [
    "DESCRIPTION_PROMPT",
    "DescriptionCache",
    "SceneDescriber",
    "parse_description_batch",
    "prepare_description_batch",
    "source_description_recipe",
    "validate_description_workers",
    "SEARCH_VERIFICATION_PROMPT",
    "parse_search_verification",
    "prepare_search_verification",
]
