"""Registry for creating the configured director provider."""

from typing import Optional, Type

from clipflow.planning.adapters.anthropic import AnthropicDirectorProvider
from clipflow.planning.adapters.base import DirectorProvider
from clipflow.planning.adapters.gemini import GeminiDirectorProvider
from clipflow.planning.adapters.openai import OpenAIDirectorProvider


class DirectorProviderFactory:
    """Resolve provider names to adapter classes without coupling the CLI to APIs."""

    _providers: dict[str, Type[DirectorProvider]] = {
        provider.name: provider
        for provider in (
            GeminiDirectorProvider,
            OpenAIDirectorProvider,
            AnthropicDirectorProvider,
        )
    }

    @classmethod
    def create(
        cls,
        name: str,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> DirectorProvider:
        """Build an adapter using a case-insensitive provider name.

        :raises ValueError: If the name is not registered.
        """
        try:
            provider_type = cls._providers[name.lower()]
        except KeyError as error:
            available = ", ".join(sorted(cls._providers))
            raise ValueError(f"Unknown director provider '{name}'. Choose from: {available}.") from error
        return provider_type(api_key=api_key, model=model)
