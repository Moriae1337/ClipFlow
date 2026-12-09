"""Construct default adapters at the application boundary."""

from typing import Optional


def create_director_provider(name="openai", *, api_key: Optional[str] = None, model: Optional[str] = None):
    """Construct the selected provider; requests run only when it is called."""
    from clipflow.planning.adapters.factory import DirectorProviderFactory

    return DirectorProviderFactory.create(name, api_key=api_key, model=model)


def create_vision_provider(name: str, root, *, url: Optional[str] = None, model: Optional[str] = None):
    """Construct an API provider for image-only requests, reading missing keys from ``root/.env``.

    :param url: Local server base URL; found among the usual local ports when omitted.
    :param model: Local model name; the server's only model when omitted.
    """
    import os
    from pathlib import Path

    env = Path(root) / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"'))
    if name == "local":
        from clipflow.planning.adapters.local import LocalDirectorProvider

        return LocalDirectorProvider(url=url, model=model)
    return create_director_provider(name)


def create_dialogue_preparation_service(cache=None):
    """Inject default recognition and optional caching without loading model weights."""
    from clipflow.dialogue.adapters.whisper import SourceDialogueTranscriber
    from clipflow.dialogue.preparation.service import DialoguePreparationService

    return DialoguePreparationService(transcriber=SourceDialogueTranscriber(cache=cache))


def create_dialogue_separator():
    """Construct a separator that loads weights only for selected phrases."""
    from clipflow.dialogue.adapters.demucs import DemucsDialogueSeparator

    return DemucsDialogueSeparator()


def create_effects_separator():
    """Construct the source-effects separator; weights load on first use."""
    from clipflow.effects.adapters.bandit import BanditEffectsSeparator

    return BanditEffectsSeparator()
