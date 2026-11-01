"""Provider-neutral request types and shared provider behavior."""

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Optional

from clipflow.contracts.inference import DirectorRequest as DirectorRequest
from clipflow.contracts.inference import TransientDirectorProviderError as TransientDirectorProviderError
from clipflow.tracing import annotate_trace, span

logger = logging.getLogger(__name__)


class DirectorProvider(ABC):
    """Template method shared by provider adapters; subclasses implement one API call."""

    name = "provider"
    default_model = ""
    api_key_env = ""
    attempts = 2
    timeout_seconds = 120.0

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        attempts: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self.api_key = api_key or os.environ.get(self.api_key_env)
        self.model = model or self.default_model
        self.attempts = max(1, attempts if attempts is not None else type(self).attempts)
        self.timeout_seconds = timeout_seconds or type(self).timeout_seconds

    def generate(self, request: DirectorRequest, repair_hint: Optional[str] = None) -> str:
        """Return provider text using bounded retries only for transient failures.

        :raises TransientDirectorProviderError: If transient failures exhaust retries.
        Non-transient errors propagate unchanged; returned text is not validated.
        """
        for attempt in range(self.attempts):
            try:
                with span("provider.request"):
                    annotate_trace(
                        provider=self.name,
                        model=self.model,
                        attempt=attempt + 1,
                        repair=repair_hint is not None,
                        scene_card_count=len(request.scene_cards),
                        timeout_seconds=self.timeout_seconds,
                    )
                    logger.info(
                        "Director request: %s / %s | attempt %d/%d | repair=%s",
                        self.name,
                        self.model,
                        attempt + 1,
                        self.attempts,
                        repair_hint is not None,
                    )
                    return self._generate_once(request, repair_hint)
            except Exception as error:
                if not self.is_transient_error(error):
                    raise
                if attempt + 1 == self.attempts:
                    raise TransientDirectorProviderError(self.name, error) from error
                delay = min(2**attempt, 4)
                logger.warning(
                    "%s request failed (%s); retrying in %ss (%d/%d)",
                    self.name,
                    type(error).__name__,
                    delay,
                    attempt + 2,
                    self.attempts,
                )
                with span("provider.retry_wait"):
                    annotate_trace(seconds=delay)
                    time.sleep(delay)
        raise RuntimeError("Provider retry loop ended unexpectedly.")

    def is_transient_error(self, error: Exception) -> bool:
        """Return whether a provider-specific error is safe to retry."""
        return False

    @abstractmethod
    def _generate_once(self, request: DirectorRequest, repair_hint: Optional[str]) -> str:
        """Perform one API request and return its text output."""
        raise NotImplementedError
