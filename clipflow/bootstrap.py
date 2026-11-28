"""Construct default adapters at the application boundary."""

from typing import Optional


def create_director_provider(name="openai", *, api_key: Optional[str] = None, model: Optional[str] = None):
    """Construct the selected provider; requests run only when it is called."""
    from clipflow.planning.adapters.factory import DirectorProviderFactory

    return DirectorProviderFactory.create(name, api_key=api_key, model=model)


def create_vision_provider(name: str, root):
    """Construct an API provider for image-only requests, reading missing keys from ``root/.env``."""
    import os
    from pathlib import Path

    env = Path(root) / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"'))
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
