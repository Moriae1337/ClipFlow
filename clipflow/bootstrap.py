"""Construct default adapters at the application boundary."""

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
