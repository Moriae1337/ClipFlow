"""Construct default adapters at the application boundary."""

from typing import Optional


def create_vision_provider(
    name: str,
    root,
    *,
    url: Optional[str] = None,
    model: Optional[str] = None,
):
    """Construct the optional local vision provider."""
    if name != "local":
        raise ValueError("Only local vision providers are supported")

    from clipflow.planning.adapters.local import LocalDirectorProvider

    return LocalDirectorProvider(url=url, model=model)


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
