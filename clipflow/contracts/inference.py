"""Requests and the replaceable model boundary used by planning services."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol

from clipflow.contracts.media import SceneCard


class TransientDirectorProviderError(RuntimeError):
    """A provider stayed unavailable after the shared bounded retry policy."""

    def __init__(self, provider: str, cause: Exception):
        super().__init__(f"{provider} temporarily unavailable: {cause}")
        self.provider = provider
        self.cause = cause


@dataclass(frozen=True)
class DirectorRequest:
    system_prompt: str
    storyboard: Dict[str, Any]
    scene_cards: List[SceneCard]
    response_schema: type
    # Optional problems-finder for an answer; not part of equality or cache keys.
    answer_check: Optional[Callable[[str], List[str]]] = field(default=None, compare=False, repr=False)


class DirectorModel(Protocol):
    name: str
    model: str

    def generate(self, request: DirectorRequest, repair_hint: Optional[str] = None) -> str:
        """Return structured output; exhausted transient failures allow local fallback.

        :raises TransientDirectorProviderError: After bounded transient retries.
        Non-transient failures and cancellation propagate.
        """
        ...


# Shared request shape supports both scene descriptions and director planning.
ModelRequest = DirectorRequest
StructuredModel = DirectorModel
